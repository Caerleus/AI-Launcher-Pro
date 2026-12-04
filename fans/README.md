# Fan daemon (optional)

`ainode-fans` keeps the fans of a machine at the speed its temperatures ask for. It is **off by default**: a machine whose fans are not on a controllable header (most laptops, many servers) needs nothing from it.

It is for machines like a passive datacenter GPU (MI50, Tesla) cooled by case fans: the board's own fan curve follows the CPU, not the card that is getting hot.

| File | Installed as |
|---|---|
| `ainode-fans` | `/usr/local/sbin/ainode-fans` (root:root, 0755) |
| `ainode-fans.service` | `/etc/systemd/system/ainode-fans.service` |
| `ainode-fans.toml.example` | `/etc/ainode-fans.toml`, only if that file does not exist; it is yours after that |

The node never sets a fan. It reads `/run/ainode-fans/state.json` (`node_fans`, the Fans card of the page) and warns in `node_status` when the daemon stops updating, a fan told to run stays at 0 rpm, or a sensor cannot be read.

## Turning it on

```
sudo ./install.sh --with-fans          # copies the files, starts nothing
sudo ainode-fans probe                 # each fan output at 100 %, one at a time: which ones have a fan, how fast
sudoedit /etc/ainode-fans.toml         # name the fans, choose their sensors and curves
sudo ainode-fans check                 # what every name finds on this machine
sudo ainode-fans run --dry-run --once  # read and decide, write nothing
sudo systemctl enable --now ainode-fans
```

`probe` stops when any sensor reaches `--max-temp` (70 C by default) and puts every output back as it found it. Watch the machine while it runs: a fan that is not in the case's airflow is told to run too.

## How it decides

Each `[[fans]]` entry follows the **hottest** of its `sensors` (a GPU's junction and memory, the CPU) through a `curve` of `[temperature, duty]` points, averaged over `average_window_s`, limited to `duty_min`..`duty_max`, and moved by at most `step_up_pct` / `step_down_pct` per cycle. Several fans can share one output (three fans on one header are one `[[fans]]` entry).

Safe by default: a sensor that cannot be read sends its fans to `sensor_lost_duty_pct` (100), a sensor at `critical_temp_c` sends them to 100 %, and when the daemon stops it gives every output back as it found it (the board's automatic mode).

## Identity, not numbers

The `hwmonN` numbers change with the boot and with the cables. A fan is `{ chip = "nct6779", pwm = 1 }` and a sensor `{ chip = "amdgpu", pci = "0000:43:00.0", temp = 2 }`: found by chip name and PCI address (`lspci -D`), never by number. Moving a fan to another header means changing `pwm` in the file.

## Safety of the install

The daemon runs as root, so `install.sh` puts it where only root can write (the node's user can write the checkout, so nothing runs from there), refuses a file it did not write, and the configuration never contains a path: the daemon writes only `pwmN` and `pwmN_enable` of the chips it finds, and its own state file under `/run/`. Isolated Python (`-I`), standard library only.

`install.sh --uninstall` removes the daemon and the unit and keeps your `/etc/ainode-fans.toml`.
