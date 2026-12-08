# Models in this folder

Every model here is CC0 1.0 (public domain): no credit is required, and this file gives it anyway. Nothing else is in this folder. Downloaded 2026-11-30.

| File | What | Made by | Source | Version | Licence |
|---|---|---|---|---|---|
| `characters/male.glb`, `characters/female.glb` | Superhero Male and Superhero Female, rigged (humanoid, 65 bones) | Quaternius | https://quaternius.itch.io/universal-base-characters (the Download button of https://quaternius.com/packs/universalbasecharacters.html) | the free "Standard" zip, `Universal Base Characters[Standard].zip`, 122 MB; the pack lists 6 characters in Superhero, Regular and Teen proportions, and the Standard zip holds the two Superhero ones (wide shoulders; the Regular proportions are not in the free zip, and whether the paid Source pack has them was not checked) | CC0 1.0 (its `License_Standard.txt`) |
| `characters/motion.glb` | the animation library's armature (its rest pose) and two of its clips, `Idle_Loop` and `Walk_Loop` | Quaternius | https://quaternius.itch.io/universal-animation-library (https://quaternius.com/packs/universalanimationlibrary.html) | the free "Standard" zip, `Universal Animation Library[Standard].zip`, 15 MB, v3.0 of 2026-06-16 (its changelog); the files used are `UAL1_Standard.glb` (no root motion) and, to measure the stride, `UAL1_Standard_RM.glb` | CC0 1.0 (its `License.txt`) |
| `vehicles/sedan.glb`, `suv.glb`, `van.glb`, `truck.glb`, `delivery.glb` | sedan, SUV, van, pickup truck, box (delivery) truck | Kenney | https://opengameart.org/content/car-kit (`kenney_car-kit_3.1.zip`, 4.8 MB) | Car Kit 3.1 (its `License.txt`, created 2026-04-02) | CC0 1.0 |
| `vehicles/bus.glb`, `vehicles/bicycle.glb` | Bus, Bicycle | Quaternius | https://opengameart.org/content/lowpoly-public-transport (`Public Transport_0.zip`, 1.4 MB, uploaded 2018-04-05) | the pack as uploaded (OBJ files used) | CC0 (its page) |

Kenney's Car Kit has no bus, and Quaternius' packs here have no sedan or van, so the two are used for what each has.

## What was done to them

Offline, once, with a throwaway script that is not in the repo (the steps are all here):

1. **Characters.** The glTF of each Superhero character (`Godot - UE` folder) was kept whole (body, eyes, eyebrows), with:
   - the base-colour textures re-encoded as WebP (2048 px skin, 256 px eyes and eyebrows), the normal and roughness textures dropped (a flat roughness of 0.85), the second to fourth texture coordinates and the vertex colours dropped;
   - a vertex attribute `_REGION` added to the body: for each vertex, the sum of its skin weights on the bones of the upper body (`spine_*`, `clavicle_*`, `upperarm_*`, `lowerarm_*`), of the lower body (`pelvis`, `thigh_*`, `calf_*`) and of the feet (`foot_*`, `ball_*`). The viewer tints by it (`lib/characters.ts`: the body is one material over a skin atlas, so the split into clothes by region is by bones, not by material).
2. **Motion.** The two clips, their scale tracks and every translation track but the pelvis' dropped (the bones' lengths are each character's own), the mannequin's mesh and skin dropped. Walk_Loop is 1.333 s long and its root moves 1.300 m in it (measured on the `_RM` file); Jog_Fwd_Loop moves 5.000 m in 0.933 s, a sprint's 5.4 m/s, so it was left out.
3. **Cars.** Kenney's Car Kit models use one 512 px palette (`Textures/colormap.png`, kept inside the file). A vertex attribute `_PAINT` marks the vertices whose texel is in the body paint's swatch (a column of four 32-texel cells: sedan `u` cell 13, `v` cells 4 to 7; SUV and truck `u` 7, `v` 4 to 7; van `u` 15, `v` 4 to 7; box truck `u` 13, `v` 8 to 11, white), holding 1 over that swatch's mean luminance; the viewer tints those and only those.
4. **Bus and bicycle.** The OBJ files were converted to glTF with three.js's own `OBJLoader`, `MTLLoader` and `GLTFExporter`; the pack's flat grey materials were given colours by name (glass, lights, trim, tyres), the paint ones marked with `_PAINT` as above, and each model turned so that it faces +z, as Kenney's do.
5. **All.** Unused data pruned and de-duplicated, then compressed with **meshopt** (`EXT_meshopt_compression`, glTF-Transform 4 with meshoptimizer's encoder, level `medium`).

## Size

Loaded with three.js's `GLTFLoader` and its `MeshoptDecoder` (`three/examples/jsm/libs/meshopt_decoder.module.js`, **29,256 bytes**, the decoder's WebAssembly inside it; Draco was not used, its decoder is 285,747 bytes of WebAssembly). Meshopt also keeps skinned meshes and animation as they are.

| File | Bytes |
|---|---:|
| `characters/male.glb` | 254,948 |
| `characters/female.glb` | 259,548 |
| `characters/motion.glb` | 75,248 |
| `vehicles/sedan.glb` | 65,436 |
| `vehicles/suv.glb` | 72,296 |
| `vehicles/van.glb` | 66,064 |
| `vehicles/truck.glb` | 66,312 |
| `vehicles/delivery.glb` | 71,712 |
| `vehicles/bus.glb` | 40,824 |
| `vehicles/bicycle.glb` | 76,136 |
| **Total** | **1,048,524** |
