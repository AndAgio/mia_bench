"""Tiny ImageNet's loader and ImageNet's Kaggle layout on small copies of their folders, and MultiDatasets'
arguments."""
from pathlib import Path
import os
import sys
import tempfile
import unittest

from PIL import Image
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import import_dataset_by_name
from src.data.helpers import MultiDatasets, stored_labels
from src.data.tinyimagenet import TinyImageNet

# Two classes, created in reverse order of their WordNet ids, with two training images each.
WORDNET_IDS = ['n02', 'n01']
VALIDATION = [('val_0.JPEG', 'n02'), ('val_1.JPEG', 'n01'), ('val_2.JPEG', 'n02')]


def make_tiny_imagenet(root):
    """A copy of Tiny ImageNet's layout, with 8x8 images and a hidden file as macOS leaves them."""
    for wordnet_id in WORDNET_IDS:
        images = Path(root, 'train', wordnet_id, 'images')
        images.mkdir(parents=True)
        for k in (1, 0):
            Image.new('RGB', (8, 8)).save(images / f'{wordnet_id}_{k}.JPEG')
    Path(root, 'train', '.DS_Store').write_text('')
    validation = Path(root, 'val', 'images')
    validation.mkdir(parents=True)
    for name, _ in VALIDATION:
        Image.new('RGB', (8, 8)).save(validation / name)
    Path(root, 'val', 'val_annotations.txt').write_text(
        ''.join(f'{name}\t{wordnet_id}\t0\t0\t8\t8\n' for name, wordnet_id in VALIDATION))


class TinyImageNetTests(unittest.TestCase):
    def test_classes_and_images_are_numbered_in_sorted_order(self):
        with tempfile.TemporaryDirectory() as root:
            make_tiny_imagenet(root)
            train = TinyImageNet(root=root, train=True, download=False)
            self.assertEqual(train.wordnet_to_idx, {'n01': 0, 'n02': 1})
            self.assertEqual([os.path.basename(path) for path in train.data],
                             ['n01_0.JPEG', 'n01_1.JPEG', 'n02_0.JPEG', 'n02_1.JPEG'])
            self.assertEqual(train.targets, [0, 0, 1, 1])

    def test_the_validation_set_loads_on_its_own(self):
        with tempfile.TemporaryDirectory() as root:
            make_tiny_imagenet(root)
            validation = TinyImageNet(root=root, train=False, download=False)
            self.assertEqual(validation.targets, [1, 0, 1])
            image, label = validation[1]
            self.assertEqual((image.size, label), ((8, 8), 0))

    def test_a_missing_dataset_raises_without_download(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                TinyImageNet(root=root, train=True, download=False)


class Quiet:
    """Swallows the loader's messages."""
    def print_it(self, *args, **kwargs):
        """Print nothing."""


def make_kaggle_imagenet(root):
    """ImageNet as Kaggle distributes it: class folders for training, a flat validation folder, and the class names."""
    for wordnet_id, names in (('n01', ['a', 'b']), ('n02', ['c', 'd'])):
        folder = Path(root, 'train', wordnet_id)
        folder.mkdir(parents=True)
        for name in names:
            Image.new('RGB', (8, 8)).save(folder / f'{name}.JPEG')
    Path(root, 'val').mkdir()
    for k in (1, 2, 3):
        Image.new('RGB', (8, 8)).save(Path(root, 'val', f'ILSVRC2012_val_{k:08d}.JPEG'))
    # The class names by WordNet id and the class of each validation image, as ImageNet's devkit gives them.
    torch.save(({'n01': ('tench',), 'n02': ('goldfish',)}, ['n02', 'n01', 'n02']), Path(root, 'meta.bin'))


class ImageNetKaggleLayoutTests(unittest.TestCase):
    def test_the_kaggle_folders_load_as_imagenet(self):
        with tempfile.TemporaryDirectory() as folder:
            make_kaggle_imagenet(Path(folder, 'imagenet'))
            merged = import_dataset_by_name('imagenet', datasets_folder=folder, logger=Quiet())
            self.assertEqual(len(merged), 7)
            # Training images first, then the validation images sorted into their classes.
            self.assertEqual(stored_labels(merged), [0, 0, 1, 1, 0, 1, 1])
            image, label, original_index, _ = merged[4]
            self.assertEqual((tuple(image.shape), label, original_index), ((3, 224, 224), 0, 4))


class MultiDatasetsTests(unittest.TestCase):
    def test_datasets_and_ids_go_together(self):
        data = TensorDataset(torch.zeros(2, 1))
        with self.assertRaises(ValueError):
            MultiDatasets(datasets=[data])
        with self.assertRaises(ValueError):
            MultiDatasets(ids=['train'])
        self.assertEqual(MultiDatasets(datasets=[data], ids=['train']).get_ids(), ['train'])
        self.assertEqual(MultiDatasets().get_ids(), [])


if __name__ == "__main__":
    unittest.main()
