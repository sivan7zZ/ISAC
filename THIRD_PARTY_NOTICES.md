# Third-party notices

ISAC v3.4.0 is packaged from source revision `2b1f7fbd05e816646c9c12efacb8f962c08a1c32`. The distribution reorganizes the entry points, environment and configuration paths. The default compression method and parameters are taken from that revision.

- The 3D Gaussian Splatting implementation and parts of the training and rendering code retain the non-commercial research and evaluation license in [LICENSE.md](LICENSE.md). Original source notices are preserved. See [Kerbl et al.](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) and [Wang et al., Prune Wisely, Reconstruct Sharply](https://github.com/WangHaoran16/Prune-Wisely-Reconstruct-Sharply) for the upstream rendering and pruning implementations.
- The Fisher computation uses the [PUP Fisher CUDA backend](https://github.com/j-alex-hanson/rasterization_and_pup_fisher) from revision `eaef2faba21f076867c1db84c3f998e5f673762f`. See its [license](submodules/pup-fisher/LICENSE.md), [source references](submodules/pup-fisher/UPSTREAM.md) and [port record](submodules/pup-fisher/PORT_PROVENANCE.json).
- The standard renderer and nearest-neighbor extension retain their [renderer license](submodules/gaussian-rasterization/LICENSE.md) and [nearest-neighbor license](submodules/simple-knn/LICENSE.md). The renderer includes [GLM headers](submodules/gaussian-rasterization/third_party/glm/copying.txt). Its [upstream citation and build notes](submodules/gaussian-rasterization/UPSTREAM.md) are included.
- `utils/schedule_utils.py` retains the copyright of Harbin Institute of Technology and Huawei Noah's Ark Lab and the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) identifier in its source header. The release's default capped schedule lives in `utils/budgeted_rir_dpra.py`.
- The LPIPS adapter includes code from [lpips-pytorch](https://github.com/S-aiueo32/lpips-pytorch) under the [BSD 2-Clause License](lpipsPyTorch/LICENSE). The SSIM loss keeps the attribution in [LICENSE.md](LICENSE.md).
- The shared checkpoint helpers remain in `utils/distill_utils.py`. The original source notice there credits the legacy view-perturbation helper to [LightGaussian](https://github.com/VITA-Group/LightGaussian). The ISAC release entry point uses the serialization and RNG helpers.

## Model weights

- Automatic mask generation uses [Segment Anything](https://github.com/facebookresearch/segment-anything) at revision `dca509fe793f601edb92606367a655c15ac00fdf`. Download the original [ViT-H checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) and pass its path to `--mask-checkpoint`. SHA-256 is `a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e`.
- Visual evaluation uses [LPIPS v0.1](https://github.com/richzhang/PerceptualSimilarity) with VGG features. The evaluation environment fetches or loads the corresponding cached weights when first used.
