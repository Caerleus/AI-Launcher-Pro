# Moving a Docker image from one machine to another (a registry on the LAN)

A node never copies an image from a neighbour by itself (that would need ssh keys or a new door). The way that needs no new power: one machine runs a small
**registry** on the private network, you push the image there once, and every node pulls it with the recipe `image_pull`.

Example below: the registry on NODE_C (`10.0.3.1` on the cable to NODE_A), the image `llama-cpu-vulkan:avx2`. Change the names to yours.
The registry has **no password and no TLS**: use it only on a private network, and bind it to that network's address, never to `0.0.0.0`.

## 1. On the machine that has the image (NODE_C): start the registry and push

```
docker run -d --restart=always --name registry -p 10.0.3.1:5000:5000 -v registry-data:/var/lib/registry registry:2
docker tag llama-cpu-vulkan:avx2 localhost:5000/llama-cpu-vulkan:avx2
docker push localhost:5000/llama-cpu-vulkan:avx2
curl http://10.0.3.1:5000/v2/_catalog          # {"repositories":["llama-cpu-vulkan"]}
```

`localhost:5000` is trusted by Docker without any setting, so NODE_C itself needs no change. To serve a node on the other network too (for example the Fujitsu at
172.16.1.x), publish a second time with `-p 172.16.1.17:5000:5000` (use the machine's own address there).

## 2. On each node that will pull: allow the registry (once, as root)

Docker refuses a registry without TLS unless it is listed. Add it to `/etc/docker/daemon.json` (keep any keys already there):

```
{ "insecure-registries": ["10.0.3.1:5000"] }
```

then restart Docker. **A Docker restart stops the running model containers**, so do it when no model is loaded:

```
sudo systemctl restart docker
```

## 3. On each node: list the image and pull it with the recipe

In the node's `config.yaml` (edited by hand, then restart the node):

```
recipes_enabled: true                    # needs a token
recipe_images: [10.0.3.1:5000/llama-cpu-vulkan:avx2]
```

Then from a client: `recipe_plan` with `recipe: image_pull`, `params: {image: "10.0.3.1:5000/llama-cpu-vulkan:avx2"}`, read the plan, and `recipe_apply`
within 10 minutes. The preset that uses it names the same image (`images: {cpu: {avx2: 10.0.3.1:5000/llama-cpu-vulkan:avx2}}`), or you give the image a short name
on that machine with `docker tag 10.0.3.1:5000/llama-cpu-vulkan:avx2 llama-cpu-vulkan:avx2` and keep the short name in the preset. Run `ainode doctor` afterwards: it checks
that every image a preset names is on the machine.

## Notes

- The image name must be one the owner listed in `recipe_images` (exact text, registry address included): the node pulls nothing else.
- Pushing a new build of the same tag replaces it in the registry; a node pulls the newer one the next time you run the recipe again (it updates the image).
- Nothing is deleted by the node. To free space on the registry machine, remove images by hand.
