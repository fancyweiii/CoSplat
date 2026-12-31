<h1 align="center">CoSplat: Complementary Surface Geometry Learning for Generalizable Surface Reconstruction</h1>

<p align="center">
  Fance Wei, Yanan He, Zhetong Yan, Siwen Quan, Pei An, and Jiaqi Yang
  <br>
  <a href="https://arxiv.org/abs/2612.48844"><img src="https://img.shields.io/badge/arXiv-2612.48844-b31b1b" alt="arXiv"></a>
</p>


<p align="center">
  <img src="assets/pipeline.png" width="97%" alt="CoSplat pipeline with geometry-calibrated normal supervision and tangent-plane depth propagation"/>
</p>

> **Overview of CoSplat.** CoSplat uses a multi-view encoder with GCNS and TDP to predict Gaussian attributes in a single forward pass. (a) **Geometry-Calibrated Normal Supervision** uses a geometry-derived local orientation base and transfers the monocular angular residual to predict surfel normals. (b) **Confidence-Guided Tangent-Plane Depth Propagation** combines the learned normals with coarse depth to construct surface-aligned hypotheses. It validates and aggregates these hypotheses to produce refined depth.

## Installation

1. Clone and install dependencies:

```bash
conda create -y -n cosplat python=3.10
conda activate cosplat

pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

2. Prepare Monocular Normal Model:

Training and the DTU evaluation scripts use [DSINE](https://github.com/baegwangbin/DSINE) by default. For **evaluation only**, you can skip this step and use the command below with `model.encoder.normal_teacher_inference=false`.

Clone DSINE and download the [checkpoint](https://huggingface.co/camenduru/DSINE/blob/main/dsine.pt) used by the [DSINE Torch Hub loader](https://github.com/baegwangbin/DSINE/blob/main/hubconf.py). CoSplat loads `dsine.pt` from the same directory as `dsine.txt`.

```bash
git clone --depth 1 https://github.com/baegwangbin/DSINE.git third_party/DSINE
```

In [config/model/encoder/depthsplat.yaml](config/model/encoder/depthsplat.yaml), set the teacher root to the cloned repository. If you already have DSINE, use its absolute path instead.

```yaml
normal_teacher_root: third_party/DSINE
```

```text
third_party/DSINE/
└── projects/dsine/experiments/exp001_cvpr2024/
    ├── dsine.txt
    └── dsine.pt
```

### Datasets

* Download our processed dataset: [DTU](https://drive.google.com/file/d/1yFnfEjgZe3JlKOP7s023rqMiGpkNpn4D/view?usp=drive_link).

Expected folder structure:

```
├── datasets
│   ├── dtu
│   ├── ├── test
│   ├── ├── ├── 000000.torch
│   ├── ├── ├── ...
│   ├── ├── ├── index.json
```

* Download pre-processed [DTU dataset following UFORecon and VolRecon](https://github.com/IVRL/VolRecon) and  the ground truth [DTU point cloud](https://roboimagedata.compute.dtu.dk/?page_id=36). The dataset is organized as follows:

```
root_directory
├──cameras
    ├── 00000000_cam.txt
    ├── 00000001_cam.txt
    └── ...  
├──pair.txt
├──scan24
├──scan37
      ├── image               
      │   ├── 000000.png       
      │   ├── 000001.png       
      │   └── ...                
      └── mask                   
          ├── 000.png   
          ├── 001.png
          └── ...                
```

## Running

#### Checkpoints

You can download our pretrained checkpoints [here](https://drive.google.com/drive/folders/1efpSlrYNGsEn3ah1LeR4ZsThgajSjSLv?usp=drive_link).

#### Evaluation

```
# 3 views evaluation
bash eval_3_views.sh

# 2 views evaluation
bash eval_2_views.sh
```

#### Custom Data

Prepare a COLMAP scene with registered images in `images/` and a sparse reconstruction in `sparse/0/` or `sparse/`. The reconstruction must include `cameras`, `images`, and `points3D` in binary or text format. Optional masks in `masks/` should match the original image dimensions, with zero for background.

We also provided checkpoint which fine-tuned on [BlendedMVS](https://drive.google.com/drive/folders/1efpSlrYNGsEn3ah1LeR4ZsThgajSjSLv?usp=drive_link), which achieved better results on custom data.

```bash
# Check the cameras, sparse depth ranges and view groups without loading a model.
python inference.py --scene /path/to/scene --validate-only

python inference.py --scene /path/to/scene --checkpoint /path/to/blendedmvs.ckpt \
    --output-dir outputs/custom_scene
```

## Citation

If you find this project useful, please cite:

```bibtex
@misc{wei2026cosplatcomplementarysurfacegeometry,
  title = {CoSplat: Complementary Surface Geometry Learning for Generalizable Surface Reconstruction},
  author = {Fance Wei and Yanan He and Zhetong Yan and Siwen Quan and Pei An and Jiaqi Yang},
  year = {2026},
  eprint = {2612.48844},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.48844},
}
```

## Acknowledgements

Our code is based on [DepthSplat](https://github.com/cvg/depthsplat) and [2DGS](https://github.com/hbb1/2d-gaussian-splatting). Thanks to their authors for opening source of their excellent works.
