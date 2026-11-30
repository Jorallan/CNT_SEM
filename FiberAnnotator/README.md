[![Paper (Powder Technology)](https://img.shields.io/badge/DOI-10.1016/j.powtec.2020.08.034-blue.svg)](https://doi.org/10.1016/j.powtec.2020.08.034)
[![Paper (arXiv)](https://img.shields.io/badge/arXiv-2006.04552-b31b1b.svg)](https://arxiv.org/abs/2006.04552)
[![License](https://img.shields.io/github/license/maxfrei750/FiberAnnotator.svg)](https://github.com/maxfrei750/FiberAnnotator/blob/master/LICENSE) 


# FiberAnnotator
This repository holds a tool for the easy annotation of fibers, as used in the following publication:
[FibeR-CNN: Expanding Mask R-CNN to improve image-based fiber analysis](https://doi.org/10.1016/j.powtec.2020.08.034)

## Table of Contents
   * [FiberAnnotator](#FiberAnnotator)
   * [Table of Contents](#table-of-contents)
   * [Setup](#setup)
   * [Usage](#usage)
   * [Citation](#citation)

## Setup
This folder is a modified copy of the original FiberAnnotator, kept inside the CNT_SEM repository (original: https://github.com/maxfrei750/FiberAnnotator).

1. Install [conda](https://conda.io/en/latest/miniconda.html) (or any Python 3 with Tk).
2. Create the environment: `conda env create --file FiberAnnotator/environment.yml`, then `conda activate FiberAnnotator`.
3. Put the images to annotate in `Datasets/processed/annotator/` (repository root). `IMAGE_GLOB` and the other paths are set at the top of `FiberAnnotator.py`.
4. Run it from the repository root: `python FiberAnnotator/FiberAnnotator.py`

## Usage

* <kbd>Left Click</kbd>: place keypoint/select keypoint
* <kbd>Right Click</kbd>: delete last keypoint
* <kbd>Up</kbd> / <kbd>Down</kbd> / <kbd>Left</kbd> / <kbd>Right</kbd>: move active keypoint
* <kbd>W</kbd> / <kbd>A</kbd> / <kbd>S</kbd> / <kbd>D</kbd>: move active keypoint
* <kbd>Mouse Wheel Up</kbd> / <kbd>Mouse Wheel Down</kbd>: increase/decrease thickness of active fiber
* <kbd>Space</kbd>: end annotation of current fiber
* <kbd>Del</kbd>: delete current/last fiber
* <kbd>Enter</kbd> / <kbd>E</kbd>: end annotation of current image

Annotation data is saved in the same folder as the input image as soon as the annotation of an image is finished (<kbd>Enter</kbd> / <kbd>E</kbd>).

## Citation
If you use this annotation tool for a publication, then please cite it using the following bibtex-entry:
```
@article{Frei.2020,
	title = {{FibeR}-{CNN}: {Expanding} {Mask} {R}-{CNN} to improve image-based fiber analysis},
	issn = {0032-5910},
	url = {https://doi.org/10.1016/j.powtec.2020.08.034},
	doi = {10.1016/j.powtec.2020.08.034},
	journal = {Powder Technology},
	author = {Frei, M. and Kruis, F. E.},
	year = {2020},
}
```
