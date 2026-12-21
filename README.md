# FusuID

Outline-restricted vision transformer and probabilistic stage inference for identifying and dating fusulinids in thin sections (Du et al., in preparation).

FusuID identifies fusulinid genera in axial thin-section images and converts the prediction into a stratigraphic age: for every image it returns the three most probable genera with their stage ranges, the shortest run of stages holding 80 % of the age probability, and the median stage; the images of one bed can be dated jointly. Fossils photographed in rock matrix are outlined automatically (or by hand with `--outline`) and the matrix is whitened. 35 genera in the main mode, 72 in the extended mode.

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Python 3.10 or newer. Install PyTorch for your computer first (the CPU build is enough; for an NVIDIA GPU choose a CUDA build); the tested versions are in `requirements.txt`.

## Weights

Download `fusuid_main.pt`, `fusuid_extended.pt` and `outline_head.pt` from the [v1.0.0 release](https://github.com/NingfengDU/FusuID/releases/tag/v1.0.0) into `weights/` (or set `FUSUID_WEIGHTS`, or pass `--weights`); the hashes are in `weights/README.md`. The pretrained DINOv2 ViT-B/14 backbone is fetched once through `torch.hub` on the first run; `FUSUID_DINOV2_REPO` and `FUSUID_DINOV2_WEIGHTS` name local copies for offline use.

## Usage

```powershell
fusuid section1.jpg section2.jpg --out report.md --csv results.csv
fusuid --bed bed12_*.png            # date the images of one bed jointly
fusuid --outline photo.jpg          # check or correct the outline in a window
fusuid --extended plate_image.png   # 72 genera instead of 35
```

Run `fusuid --help` for all options.

```python
from fusuid import FusuID
tool = FusuID("main")                    # or "extended"; device="cpu" | "cuda", weights="..."
results, joint = tool.predict(["a.png", "b.png"], bed=True)
print(tool.report(results, joint))
tool.write_csv(results, "results.csv")
```

## Reproducing the paper

The library images are not distributed because of copyright. The source publications are listed in `data/sources.csv`; the tables in `data/` give every image under an anonymous name with its genus, species, fold and SHA-256. The training and scoring scripts of the paper and the evaluation protocol are in `paper_scripts/` — `paper_scripts/README.md` says which script gives which result, for example:

```powershell
python paper_scripts/prepare.py library
python paper_scripts/train.py main --fold 1
python paper_scripts/evaluate.py main
```

## Tests

```powershell
pip install -e ".[test]"
pytest
```

The tests of the range tables, the dating and the image preparation need no weights; the end-to-end test runs when the weights are in `weights/`.

## License

Code: MIT. Data tables in `data/` and `fusuid/data/`: CC BY 4.0. Model weights: Apache License 2.0.

## Citation

```bibtex
@article{du2026fusuid,
  title={Outline-restricted vision transformer and probabilistic stage inference for identifying and dating fusulinids in thin sections},
  author={Du, Ningfeng and Zhou, Changhao and Zhang, Yongli and Gong, Enpu and Lai, Guanming and Huang, Wentao},
  note={In preparation}
}
```

Citation metadata are in `CITATION.cff`.
