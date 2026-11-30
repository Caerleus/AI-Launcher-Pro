# Several GPUs of different kinds on one node (kind A + kind B): a design note

Status: **a plan, not an implementation.** Nothing here is built. The owner asked for the documentation only; the code waits until the cards of kind B are in the machine
and the power line has been checked. Where a statement comes from reading our own code it says so; where it is what I know of ROCm and llama.cpp it is marked **(not verified)**;
where I do not know, **(unknown)**.

## 1. The case

NODE_A (workstation-class board, 64 GB RAM) has one **GPU of kind A** (RDNA2, `gfx1030`, 16 GB) today and will get two **GPUs of kind B** (Vega 20, `gfx906`). Both families are AMD, so both are the **`rocm` backend**
for the node. The owner's aims (his words in the project notes): use the cards together for large models, run different models on different cards at the same time, and keep the electrical load
under control (one overload has already tripped the breaker, with two nodes on the same line).

## 2. What the node does today (from reading the code)

| Where | Today |
|---|---|
| `config.py` `gpus:` | One entry per card: a list of device files (an AMD card, backend `rocm`) or `{backend, devices | index}`. The entry knows the **backend**, not the card's model or architecture. |
| `NodeConfig.backend_of(cards)` | A load over several cards must be **one backend**; mixing `rocm` and `nvidia` is refused. Two `rocm` cards of different architectures pass this rule, because both are `rocm`. |
| `presets.py` `image_for(backend)` | The image is chosen **per backend** (`images: {rocm: ..., vulkan: ..., cpu: {...}}`), never per architecture. |
| `launcher.py` `plan()` | One `docker run`: `--device` files of the chosen cards, the preset's `backends.<backend>.env` and `.args`, and the node's own arguments (`-ngl 99`, `--flash-attn on`, ...). The preset's `args` come last, so they win. |
| `gpubackends.py` | Memory, temperature, load and power per card (`rocm-smi`, sysfs); the **power is read, never set**. |
| Recipes | Root work goes through the helper and an allow-list of steps (`wol_enable`, `amd_gpu_access`, ...). There is no step that sets a power limit. |

So the node would **start** a model on a GPU of kind A and on two of kind B today, but with **one image and one set of options for every card**, which is where it gets wrong.

## 3. What is missing, in the order it hurts

1. **One image for two architectures.** An image built for `gfx1030` does not run on `gfx906` and the other way round, unless it was built with both targets **(not verified for the ROCm and llama.cpp versions the owner uses; support for `gfx906` in recent ROCm releases is reduced: check before building)**. The preset needs to say which image goes with which card, or name one image that carries both.
2. **Options per architecture.** Environment such as `HSA_OVERRIDE_GFX_VERSION`, `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`, and engine arguments differ by card **(not verified which ones the owner will need: found by testing)**.
3. **How a model is split over unequal cards.** With llama.cpp the split is `--tensor-split` (a ratio per card) and `--main-gpu`, and `--split-mode` (`layer` or `row`) **(not verified for the engine builds in use, and the owner's own engines, tandem and others, may differ)**. Today a client can only set them by hand in the preset's `args`, with no check that the ratios match the cards.
4. **A power limit per card.** The node cannot set one. It needs root (`rocm-smi --setpoweroverdrive` or the sysfs file under `hwmon`, both root-only **(not verified: confirm on a kind-B and a kind-A card)**), and it is lost at reboot unless a unit re-applies it (the same shape as `wol_enable`).
5. **A power budget for the whole node.** Nothing stops a load that, with the limits set, still draws more than the line can carry.
6. **Seeing it.** `node_gpu`/`node_status` show a card by number; a card should also say what it is (name and architecture) so the page and a client do not guess.

## 4. Proposed design

Kept small and explicit, in the style of the rest of the node: **the owner writes it in `config.yaml` and in the preset, the node checks it, a client chooses among what was written.**

### 4.1 Config: say what each card is, and its limit

```yaml
gpus:
  "0": {backend: rocm, devices: [/dev/dri/card1, /dev/dri/renderD128], arch: gfx1030, power_limit_w: 200}     # kind A
  "1": {backend: rocm, devices: [/dev/dri/card2, /dev/dri/renderD129], arch: gfx906,  power_limit_w: 180}     # kind B
  "2": {backend: rocm, devices: [/dev/dri/card3, /dev/dri/renderD130], arch: gfx906,  power_limit_w: 180}     # kind B
power_budget_w: 600        # optional: the sum of the limits of the cards a load uses may not exceed it
```

(The numbers are examples, not advice: the owner chooses them from the cards' own limits and the power line.) `arch` is optional and defaults to "unknown"; the old list form keeps working unchanged.
`arch` must be one word of the form `gfx` + digits/letters; it is only a label the preset can match against, the node does not probe it (it could later compare it with `rocminfo`).

### 4.2 Preset: an image and options per architecture, and the split

```yaml
images:
  rocm:
    gfx1030: llama-rocm-rx6800:latest
    gfx906: llama-rocm-kind-b:latest
    "gfx1030+gfx906": llama-rocm-mixed:latest        # one image that carries both, for a load over unlike cards
backends:
  rocm:
    env: {}
    by_arch:
      gfx906: {env: {...}, args: [...]}               # only what that card needs
gpus:
  both: {context: 65536, split: {"0": 3, "1": 1, "2": 1}, main_gpu: "0", split_mode: layer}
```

- **Image choice.** One card, or several of the same architecture: the image of that architecture. Several cards of **different** architectures: the image whose key lists all of them (`gfx1030+gfx906`); **no such key means the load is refused**, with the message saying which key is missing. Nothing is guessed. A preset that gives a single string keeps working as today.
- **Options.** `by_arch` is merged **after** `backends.rocm` and **before** the preset's own `args`, so the existing rule "the preset's args come last and win" holds. `preview` shows who set each one (it already does for `node`, `preset`, `backend`; a fourth source, `arch`, is added).
- **Split.** `split` (ratios per card), `main_gpu` and `split_mode` become named fields the node turns into the engine's arguments, **checked**: every card named must be one of the cards the load uses, ratios positive, and a card the load uses but `split` omits is refused. Until the engine builds are tested, these fields are optional and `args` stays available to do it by hand.
- **Memory check.** The node already knows each card's total memory. Before a load it can compare the model file size and the KV estimate with the sum of the cards' free memory and refuse early with a clear message **(the estimate is rough and depends on the engine: advisory first, a hard refusal only if the owner turns it on)**.

### 4.3 Power: set by a recipe, never by a client call

Setting a power limit changes how a machine behaves and needs root, so it follows the recipe rules (plan, then approval, level 2, `recipes_enabled`, the helper):

- A recipe **`gpu_power_limit`**: reads each card's `power_limit_w` from `config.yaml` (a client does not pass the number), shows in the plan the current and the new value per card, and applies them as root through the helper with an allow-list of the exact files/commands and a **range check** (the helper refuses a value outside the min/max the card itself reports).
- **Persistence:** a small systemd unit writes the same values at boot, like `wol_enable`. The recipe says what it installed and how to remove it. Nothing is deleted by the node.
- **Budget guard (no root needed):** `preset_load_start` and `profile_load_start` sum `power_limit_w` over the cards the load will use **plus the cards already busy** and refuse above `power_budget_w`. It is a guard on what the node starts, not a measurement: `node_status` keeps showing the real draw.
- **Display:** per card, name, `arch`, the configured limit and the real draw, on `node_gpu`, `node_status` and the page.

### 4.4 What does not change

Backends other than `rocm` (nvidia, vulkan, intel) keep their rules. "Both" over different **backends** stays refused. The node still never deletes files, never takes a free command from a client, and the helper stays the only thing that runs as root.

## 5. Order of work, when it starts

1. Read-only first: `arch` and `power_limit_w` in the config and shown everywhere (no behaviour change). Tests: the config rules, the old form still loading.
2. Image and options by architecture, with the refusal when a combination has no image; `preview` with the new source. Tests: one test per rule above, with the fake Docker, as for the other backends.
3. Split fields and the memory check (advisory).
4. `gpu_power_limit` recipe and its unit, with the helper's range check; then the budget guard.
5. A live test on NODE_A with the real cards, **before** anything is called done. The first real run decides the **(not verified)** items above; this note is corrected from what is found.

## 6. Questions for the owner (the answers change the design)

- Does the build for `gfx906` run on the ROCm and llama.cpp versions he wants, or does it need an older image? One image for both, or two, decides whether the `gfx1030+gfx906` key is needed.
- Which models need the three cards **together**, and which run one per card? That decides how much the split fields matter.
- Does he want the power limits set by the node at all, or only shown? And the line's real limit, for `power_budget_w`.
- The ZLUDA idea in his notes (showing a kind-B card to an engine as an NVIDIA card) is a different path from this note: with ZLUDA the cards would be `backend: nvidia`-like to the engine, and the whole "per architecture" part would not apply. This note covers the ROCm path only.
