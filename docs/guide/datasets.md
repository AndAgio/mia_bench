# Datasets

`--dataset` picks the dataset, {{default_dataset}} by default:

```{include} ../_generated/datasets.md
```

The training and test sets of each dataset are merged, and the benchmark splits them again between the defender and
the attacker (see [How an experiment runs](experiment.md)). Image inputs are normalized with their dataset's
per-channel mean and standard deviation, after GTSRB's images are resized to 32×32 and ImageNet's are resized to 256
and cropped to their central 224×224. Tabular features are used as they are, and the tabular datasets take the tabular
MLP: `--defender_model tabular_mlp --attacker_model tabular_mlp`.

Where they come from:

- CIFAR-10, CIFAR-100, SVHN, Fashion-MNIST and GTSRB are torchvision's.
- CINIC-10 comes from the University of Edinburgh's DataShare.
- Purchase and Texas are Purchase100 and Texas100 as released in xehartnort/Purchase100-Texas100-datasets on GitHub:
  shopping records and hospital discharge records with binary features. The first 80% of records form the training
  set, the rest the test set.
- News is 20 Newsgroups, downloaded by scikit-learn, as TF-IDF features over {{news_max_features}} words, fitted on
  the training and test texts together. The features are computed once and cached in the dataset's folder.
- Tiny ImageNet comes from Stanford's CS231n site. Its 10,000 validation images, with their labels, serve as its test
  set.
- ImageNet is read from the ILSVRC2012 archives, {{imagenet_archives}}, in its folder. Downloading them takes an
  account on image-net.org: place them there yourself. Kaggle's copy of the same images works too: put its `train`
  and `val` folders (from `ILSVRC/Data/CLS-LOC`) in the dataset's folder instead of the training archive, with the
  devkit archive for the class names. Its validation images are sorted into class folders on first use.
- The synthetic datasets are generated rather than downloaded (see below).

## Synthetic datasets

`synthetic` and `subclass_synthetic` are generated, with settings that set how many of their samples a model has to
memorize:

- `synthetic` has two classes. Each sample's features form patches: one carries the class, as +1 or -1 on its first
  feature, and the others are Gaussian noise, in a random order. A share `label_flip_p` of the labels is then
  flipped: a model fits those samples only by memorizing them.
- `subclass_synthetic` has Gaussian classes around -1 and +1. A share `subclasses_p` of each class's samples comes
  from each of its rare subclasses, shifted by `subclasses_distances` from the class's centre: a long tail that a
  model has to memorize. With a shift smaller than the spread (`subclasses_noises`), a subclass barely stands out.

Their settings are in `SYNTHETIC_DATASETS`, in `src/utils/variables.py`:

```{include} ../_generated/synthetic_settings.md
```

`--synthetic_seed` picks the seed that generates them, 0 by default: each seed gives a dataset of its own, and the same
seed always gives the same samples, whatever `--seed`, which sets the split and the training as for any dataset. The
first {{synthetic_train_share}} of the samples form the training set, the rest the test set. Runs on different
seeds, or after a change of the settings, get hashes of their own, so that they never reuse each other's models.

Each sample's ground truth is kept with the data: `label_flipped` on `Synthetic` says which labels were flipped, and
`subclass` on `SubclassSynthetic` which subclass each sample comes from (the number of subclasses for the main group).

## Downloading

A dataset is downloaded into `--datasets_folder`, {{datasets_folder}} by default, the first time a run uses it. To
download datasets beforehand, name them:

```bash
python -m src.data cifar10 purchase
```

The names are {{download_names}}. Without names, every dataset is downloaded, ImageNet included. The synthetic
datasets are generated at each run, and need no download.

## Adding a dataset

A dataset is a torch `Dataset` whose items are an input and its label, with a training and a test set. To add one:

1. In `src/data/__init__.py`, load its training and test sets in `import_dataset_by_name`, with their transform. An
   image dataset also gets its mean and standard deviation in `get_dataset_mean_std`.
2. In `src/utils/configs.py`, give its input size, channels and number of classes in `get_im_size_from_name`,
   `get_im_channels_from_name` and `get_num_classes_from_name`. A tabular dataset has no input size, gives its
   number of features as its channels, and joins `TABULAR_DATASETS` in `src/utils/variables.py`.
3. Add it to the choices of `--dataset` in `src/utils/settings.py`, and give it training defaults in
   `TRAINING_DEFAULTS`, in `src/utils/training_defaults.py`.
4. Add it to `DOWNLOADS` in `src/data/__main__.py`, so that `python -m src.data` downloads it, and its name to
   `DATASET_NAMES` in `docs/conf.py`.

Some methods take values per dataset, with a fallback for the others: their pages say which.

The samples need nothing more to keep their original index: `import_dataset_by_name` merges the training and test
sets into a `MergedDataset`, which numbers them, the training samples first. Code that takes part of a dataset uses
`SubsampledDataset`, by original indices or with `SubsampledDataset.from_positions`, rather than torch's `Subset`,
which loses them.

## Parameters

```{include} ../_generated/options_datasets.md
```
