# Model weights

The weights are too large for the code repository and are distributed separately
(GitHub release https://github.com/NingfengDU/FusuID/releases/tag/v1.0.0; Zenodo DOI to be added). Put the three files in this folder,
or point the environment variable `FUSUID_WEIGHTS` (or the option `--weights`) to the folder that holds them.

| File | Content | Size | SHA-256 |
|---|---|---|---|
| `fusuid_main.pt` | main mode, 35 genera, only the patch tokens of the fossil; fine-tuned blocks 9–12, final layer norm and linear head, trained on all 2,136 library images and 779 OFM images (16 epochs) | 113.7 MB | `83dc88a92c81a1915b8c17e5b1933135c31fbebe039f26e8a92d67ce88f57b26` |
| `fusuid_extended.pt` | extended mode, 72 genera, only the patch tokens of the fossil; trained on 2,514 library images (images of genera with fewer than 20 repeated up to 20) and 745 OFM images, 16 epochs | 113.9 MB | `00156d4eb445a7fd1c62ee2851f2cb0211edfb11ca570edbdbd81ea5c4f9eed9` |
| `outline_head.pt` | outline module (convolutional head on blocks 3, 5 and 8 of the frozen backbone) | 8.7 MB | `a86f560fc0ded7d925e4da8fdd48fef350f76161f2b91e43326243fb7f9f7b08` |

Check the files with

```powershell
Get-FileHash weights\*.pt -Algorithm SHA256
```

or `sha256sum weights/*.pt` on Linux and macOS.

The checkpoints hold only the parameters changed by fine-tuning and the list of genera. The frozen part of the
network is the pretrained DINOv2 ViT-B/14 (Oquab et al., 2024; Apache License 2.0), which FusuID downloads once from
the official address (`dinov2_vitb14_pretrain.pth`, 346 MB) unless `FUSUID_DINOV2_WEIGHTS` names a local copy.

Licence of the weights: Apache License 2.0 ([LICENSE](LICENSE)). The weights were fine-tuned from DINOv2 ViT-B/14
(Apache License 2.0) and trained on the image library of this study and on images of the OFM dataset (Zhang et al.,
2024; Apache License 2.0). The images themselves are not distributed.
