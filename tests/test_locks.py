"""The locks that keep jobs running at the same time apart, checked with real processes: a lock is released when its
process is killed, a job waits for another's training of the same model and reuses it, a job continues a training
whose job was killed, and a second run of the same experiment stops."""
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.helpers import IndexedDataset, MultiDatasets
from src.trainer.train_manager import TrainManager
from src.utils import locks
from src.utils.configs import OptimizerConfigs, SchedulerConfigs, TrainConfigs
from src.utils.locks import FileLock

SPAWN = multiprocessing.get_context('spawn')


class QuietLogger:
    """Swallows TrainManager's messages, and keeps those about waiting."""
    def __init__(self):
        """Start with no message kept."""
        self.waits = []

    def print_it(self, message, *args, **kwargs):
        """Keep the messages about waiting for another run."""
        if 'waiting' in message:
            self.waits.append(message)

    def __getattr__(self, name):
        """Ignore the other logging calls."""
        return lambda *args, **kwargs: None


def train(folder, epochs, delay=0.0):
    """Train a linear model in folder, each epoch taking at least delay seconds; return the epochs run, the trained
    weights and the messages about waiting."""
    configs = TrainConfigs(optimizer_config=OptimizerConfigs(name='sgd', lr=0.1),
                           scheduler_config=SchedulerConfigs(name='const', epochs=epochs), batch_size=8,
                           device='cpu', seed=0,
                           ckpts_folder=Path(folder) / 'ckpts', resume_ckpts_folder=Path(folder) / 'resume')
    generator = torch.Generator().manual_seed(0)
    data = [IndexedDataset(TensorDataset(torch.randn(16, 4, generator=generator),
                                         torch.randint(0, 3, (16,), generator=generator)))
            for _ in range(2)]
    model = torch.nn.Linear(4, 3)
    model.name = 'linear'
    logger = QuietLogger()
    manager = TrainManager(train_configs=configs, name='model', logger=logger)
    manager.initialize_train(dataset=MultiDatasets(data, ids=['train', 'val']), model=model, configs=configs)
    original = TrainManager.train_executions

    def slow_epoch(self):
        time.sleep(delay)
        original(self)
    with patch.object(TrainManager, 'train_executions', autospec=True, side_effect=slow_epoch) as executions:
        last = manager.train(return_best_model=False, return_last_model=True)
    return executions.call_count, [p.detach().clone() for p in last.parameters()], logger.waits


def train_in_process(folder, epochs, delay, results):
    """Run train in a process of its own, and put its result in the results queue."""
    locks.POLL_SECONDS = 0.05
    results.put(train(folder, epochs, delay))


def hold_lock(path, seconds):
    """Hold the lock at path for some seconds."""
    with FileLock(path):
        time.sleep(seconds)


def wait_for(condition, seconds=60.0):
    """Wait until condition() is true, and fail after some seconds."""
    deadline = time.time() + seconds
    while not condition():
        if time.time() > deadline:
            raise TimeoutError('the other process did not get there in time')
        time.sleep(0.05)


def lock_taken(path):
    """Return whether a process took the lock at path: its holder writes itself in the file."""
    return os.path.exists(path) and os.path.getsize(path) > 0


class FileLockTests(unittest.TestCase):
    def test_a_lock_is_exclusive_and_released_when_its_process_is_killed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'a.lock')
            holder = SPAWN.Process(target=hold_lock, args=(path, 60))
            holder.start()
            try:
                wait_for(lambda: lock_taken(path))
                lock = FileLock(path)
                self.assertFalse(lock.try_acquire())
                self.assertIn(f'process {holder.pid}', lock.holder())
            finally:
                holder.kill()
                holder.join()
            self.assertTrue(lock.try_acquire())
            lock.release()

    def test_a_process_can_take_its_own_lock_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'a.lock')
            outer, inner = FileLock(path), FileLock(path)
            self.assertTrue(outer.try_acquire())
            self.assertTrue(inner.try_acquire())
            inner.release()
            # Still held: another process cannot take it.
            other = SPAWN.Process(target=hold_lock, args=(path, 0))
            other.start()
            time.sleep(1.0)
            self.assertTrue(other.is_alive())
            outer.release()
            other.join(timeout=60)
            self.assertEqual(other.exitcode, 0)


@patch.object(locks, 'POLL_SECONDS', 0.05)
class TrainingLockTests(unittest.TestCase):
    def test_a_job_waits_for_another_training_of_the_same_model_and_reuses_it(self):
        with tempfile.TemporaryDirectory() as folder:
            results = SPAWN.Queue()
            first = SPAWN.Process(target=train_in_process, args=(folder, 4, 0.3, results))
            first.start()
            wait_for(lambda: lock_taken(os.path.join(folder, 'resume', 'model', 'training.lock')))
            epochs, weights, waits = train(folder, epochs=4)
            first_epochs, first_weights, _ = results.get(timeout=120)
            first.join()
            self.assertEqual(first_epochs, 4)
            self.assertEqual(epochs, 0)
            self.assertEqual(len(waits), 1)
            for p, q in zip(weights, first_weights):
                self.assertTrue(torch.equal(p, q))

    def test_a_job_continues_the_training_of_a_killed_job(self):
        with tempfile.TemporaryDirectory() as folder:
            # Kept in a variable: a process drops its arguments once started, before the spawned child reads them.
            results = SPAWN.Queue()
            first = SPAWN.Process(target=train_in_process, args=(folder, 30, 0.3, results))
            first.start()
            wait_for(lambda: os.path.exists(os.path.join(folder, 'resume', 'model', 'last.pth')))
            first.kill()
            first.join()
            epochs, _, waits = train(folder, epochs=30)
            self.assertLess(epochs, 30)
            self.assertEqual(waits, [])


class ExperimentLockTests(unittest.TestCase):
    def test_a_second_run_of_the_same_experiment_stops(self):
        import run
        from src.utils.settings import build_parser, setup_configs_and_folder_from_settings
        with tempfile.TemporaryDirectory() as folder:
            argv = ['--dataset', 'cifar10', '--out_folder', folder]
            _, experiment_folder = setup_configs_and_folder_from_settings(build_parser().parse_args(argv))
            path = os.path.join(experiment_folder, 'experiment.lock')
            holder = SPAWN.Process(target=hold_lock, args=(path, 60))
            holder.start()
            try:
                wait_for(lambda: lock_taken(path))
                with patch.object(sys, 'argv', ['run.py', *argv]), \
                        patch.object(run, 'run_experiment') as run_experiment:
                    with self.assertRaises(SystemExit):
                        run.main()
                    run_experiment.assert_not_called()
            finally:
                holder.kill()
                holder.join()


if __name__ == '__main__':
    unittest.main()
