import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from SpacePartitioner import SpacePartitioner
from agent import Agent
from conveyor import Conveyor, FileConveyor, rotated_sizes
from deeppack3d import (
    TRAINING_EPISODES_WORKBOOK,
    TRAINING_ITERATIONS_WORKBOOK,
    TRAINING_STABILITY_WORKBOOK,
    _baseline_row,
    _training_episode_rows,
    _training_iteration_row,
    _training_stability_row,
    _write_excel,
)
from env import MultiBinPackerEnv, indices
from geometry import Cuboid
from unity_evaluator import UnityEvaluator


class FileConveyorTests(unittest.TestCase):
    def _input_file(self, contents):
        directory = tempfile.TemporaryDirectory(dir=os.path.dirname(__file__))
        path = os.path.join(directory.name, 'input.txt')
        with open(path, 'w') as file:
            file.write(contents)
        return directory, path

    def test_header_scales_pallet_and_float_boxes(self):
        directory, path = self._input_file(
            '1200 1000 1800\n\n260.35 158.75 190.5\n20 40 60\n')
        self.addCleanup(directory.cleanup)

        conveyor = FileConveyor(k=2, path=path, box_order='whd')
        np.random.seed(3)
        items = list(conveyor._iter())

        self.assertEqual(conveyor.pallet_size, (1200.0, 1800.0, 1000.0))
        self.assertEqual(conveyor.bin_size, (60, 90, 50))
        self.assertEqual(conveyor.inv_scale, 20)
        self.assertCountEqual(items, [(13, 8, 10), (1, 2, 3)])

    def test_lwh_box_order_reads_height_last_and_keeps_pallet(self):
        directory, path = self._input_file(
            '1200 1000 1800\n\n260.35 158.75 190.5\n20 40 60\n')
        self.addCleanup(directory.cleanup)

        conveyor = FileConveyor(k=2, path=path)

        self.assertEqual(conveyor.box_order, 'lwh')
        self.assertEqual(conveyor.bin_size, (60, 90, 50))
        self.assertCountEqual(list(conveyor._iter()), [(13, 10, 8), (1, 3, 2)])

    def test_headerless_file_remains_legacy_item_stream(self):
        directory, path = self._input_file('6 9 8\n7 7 10\n')
        self.addCleanup(directory.cleanup)

        conveyor = FileConveyor(k=2, path=path, box_order='whd')

        self.assertIsNone(conveyor.bin_size)
        self.assertCountEqual(list(conveyor._iter()), [(6, 9, 8), (7, 7, 10)])

    def test_reset_rebuilds_shuffle_with_seed(self):
        directory, path = self._input_file(
            '100 100 100\n\n20 20 20\n40 40 40\n60 60 60\n')
        self.addCleanup(directory.cleanup)
        conveyor = FileConveyor(k=3, path=path)

        np.random.seed(11)
        first = list(conveyor.reset()._iter())
        np.random.seed(11)
        second = list(conveyor.reset()._iter())

        self.assertEqual(first, second)


class GeometryTests(unittest.TestCase):
    def test_expanded_candidates_add_additional_anchors(self):
        baseline = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(10, 10, 10), k=1,
            verbose=False, h_pad=0, expanded_candidates=False)
        expanded = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(10, 10, 10), k=1,
            verbose=False, h_pad=0, expanded_candidates=True)

        baseline_coords = {
            (x, z) for x, _, z, _ in baseline.placeable_coords(
                baseline.packers[0], baseline.packers[0].height_map, (2, 2, 2))
        }
        expanded_coords = {
            (x, z) for x, _, z, _ in expanded.placeable_coords(
                expanded.packers[0], expanded.packers[0].height_map, (2, 2, 2))
        }

        self.assertEqual(baseline_coords, {(0, 0)})
        self.assertGreater(len(expanded_coords), len(baseline_coords))
        self.assertTrue(baseline_coords < expanded_coords)

    def test_default_padding_lets_boxes_sit_flush_with_far_edges(self):
        environment = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(10, 10, 10), k=1,
            verbose=False, expanded_candidates=True)
        packer = environment.packers[0]

        coords = {
            (x, z) for x, _, z, _ in environment.placeable_coords(
                packer, packer.height_map, (4, 2, 4))
        }

        self.assertEqual(coords, {(0, 0), (6, 0), (0, 6), (6, 6)})

    def test_release_height_ignores_padding_drift(self):
        environment = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(10, 10, 10), k=1, verbose=False)
        environment.conveyor = Conveyor(k=1, assigned_items=[(2, 2, 2), (2, 2, 2)])
        state = environment.reset()
        environment.step(indices(state[2])[0])

        # The padded top is 3.0, but a box on top physically rests at 2
        self.assertEqual(environment.packers[0].height_map[0, 0], 3.0)
        self.assertEqual(environment.release_height(0, 0, 0, 2, 2), 2.5)

    def test_rotation_is_limited_to_y_axis(self):
        self.assertCountEqual(
            rotated_sizes((13, 8, 10)),
            [(13, 8, 10), (10, 8, 13)],
        )
        self.assertEqual(rotated_sizes((10, 8, 10)), [(10, 8, 10)])

    def test_padded_occupancy_keeps_physical_utilization(self):
        partitioner = SpacePartitioner(
            (10, 10, 10), floor_height=0.5, v_pad_headroom=5.5)
        actual = Cuboid(0, 0.5, 0, 2, 2, 2)
        padded = Cuboid(0, 0.5, 0, 2.5, 2.5, 2.5)

        self.assertTrue(partitioner.add(padded, actual_cuboid=actual))
        self.assertFalse(partitioner.fit(Cuboid(2, 0.5, 0, 2.5, 2.5, 2.5)))
        self.assertTrue(partitioner.fit(Cuboid(2.5, 0.5, 0, 2.5, 2.5, 2.5)))
        np.testing.assert_array_equal(
            partitioner.height_map[:2, :2], np.full((2, 2), 3.0))
        np.testing.assert_array_equal(
            partitioner.actual_height_map[:2, :2], np.full((2, 2), 2.0))
        self.assertAlmostEqual(partitioner.space_utilization(), 0.008)

    def test_original_reward_uses_physical_geometry(self):
        environment = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(10, 10, 10), k=1, verbose=False)
        environment.conveyor = Conveyor(k=1, assigned_items=[(2, 2, 2)])
        state = environment.reset()
        action = indices(state[2])[0]

        _, reward, done = environment.step(action)

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 0.52)
        self.assertAlmostEqual(
            environment.used_packers[0].space_utilization(), 0.008)

    def test_non_square_maps_resize_for_original_network(self):
        environment = MultiBinPackerEnv(
            n_bins=1, max_bins=1, size=(60, 90, 50), k=2, verbose=False)
        placement_map = environment.p_map(0, (2, 3, 4, 5, 6, 7))

        self.assertEqual(placement_map.shape, (50, 60))
        self.assertEqual(Agent._resize_map(placement_map).shape, (32, 32))

    def test_memory_chunks_load_old_and_compressed_formats(self):
        import collections
        import pickle
        from agent import pack_transition, unpack_transition

        old = [([[1, 2, 3]], np.ones((1, 4)), Cuboid(0, 0, 0, 1, 2, 3), 0.5, False)]
        new = [([[4, 5, 6]], np.zeros((1, 4)), None, 1.0, True)]
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as directory:
            os.makedirs(os.path.join(directory, 'agent_memory'))
            for iteration, chunk in ((9, old), (19, [pack_transition(t) for t in new]), (29, new)):
                with open(os.path.join(directory, 'agent_memory', f'iteration_{iteration:04d}.pkl'), 'wb') as f:
                    pickle.dump(chunk, f)
            agent = SimpleNamespace(memory=collections.deque(maxlen=10))

            n_files = Agent.load_memory_chunks(agent, directory, 19)

        self.assertEqual(n_files, 2)
        self.assertTrue(all(isinstance(t, bytes) for t in agent.memory))
        loaded = [unpack_transition(t) for t in agent.memory]
        self.assertEqual(loaded[0][0], [[1, 2, 3]])
        self.assertEqual(loaded[0][2].depth, 3)
        np.testing.assert_array_equal(loaded[1][1], np.zeros((1, 4)))


class UnityTests(unittest.TestCase):
    def test_evaluator_writes_placements_and_loads_raw_result(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as directory:
            process = SimpleNamespace(returncode=0, stderr=b'')

            def fake_run(command, **kwargs):
                output_path = command[command.index('-output') + 1]
                with open(output_path, 'w') as file:
                    json.dump({
                        'total_placements': 1,
                        'evaluated_steps': 1,
                        'final_stability_score': 0.9,
                        'steps': [],
                    }, file)
                return process

            with mock.patch('unity_evaluator.subprocess.run', side_effect=fake_run) as run, \
                    mock.patch('unity_evaluator.os.access', return_value=True):
                evaluator = UnityEvaluator(
                    '/fake/unity', directory, max_parallel=1, timeout=7)
                evaluator.submit([{
                    'bin': 0,
                    'x': 0,
                    'y': 0.5,
                    'z': 0,
                    'w': 2,
                    'h': 2,
                    'd': 2,
                }], 4)
                evaluator.wait_all()
                result = evaluator.drain()[0]
                evaluator.shutdown()

            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['stability']['final_stability_score'], 0.9)
            self.assertTrue(os.path.exists(result['placements_file']))
            command = run.call_args.args[0]
            self.assertIn('-headlessEval', command)
            self.assertEqual(run.call_args.kwargs['timeout'], 7)

    def test_evaluator_rejects_missing_executable(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as directory:
            with self.assertRaises(FileNotFoundError):
                UnityEvaluator(os.path.join(directory, 'missing.x86_64'), directory)

    def test_summary_uses_raw_final_step_statistics(self):
        agent = SimpleNamespace(
            ep_history=[([0.25], 1, 3.5, 4)])
        environment = SimpleNamespace(
            size=(60, 90, 50), h_pad=0.5, v_pad=0.5)
        conveyor = SimpleNamespace(
            pallet_size=(1200.0, 1800.0, 1000.0))
        result = {
            'episode_id': 7,
            'status': 'completed',
            'error': None,
            'placements_count': 4,
            'placements_file': 'placements.jsonl',
            'stability_file': 'stability.json',
            'stability': {
                'evaluated_steps': 4,
                'final_stability_score': 0.8,
                'final_tilt_stability_score': 0.9,
                'final_motion_stability_score': 0.7,
                'steps': [{
                    'num_tipped_boxes': 1,
                    'num_wobbling_boxes': 2,
                    'num_unstable_boxes': 3,
                }],
            },
        }

        row = _baseline_row(
            result, agent, 0, 'bl', 'test', '1', 0, 7,
            environment, conveyor)

        self.assertEqual(row['items_packed'], 4)
        self.assertEqual(row['final_unstable_boxes'], 3)
        self.assertEqual(row['final_stability_score'], 0.8)
        self.assertEqual(row['rotation_policy'], 'original_and_y_axis_only')


class TrainingLoggingTests(unittest.TestCase):
    def test_episode_and_iteration_rows_use_only_requested_history_slice(self):
        agent = SimpleNamespace(
            ep_history=[
                ([0.1], 1, 1.0, 1),
                ([0.25, 0.5], 2, 3.0, 4),
                ([0.75], 1, 5.0, 6),
            ],
        )

        episode_rows = _training_episode_rows(agent, 1, 3, iteration=7)
        iteration_row = _training_iteration_row(
            agent, 1, 3, iteration=7)

        self.assertEqual(len(episode_rows), 3)
        self.assertEqual(
            [row['episode'] for row in episode_rows], [0, 0, 1])
        self.assertEqual(
            [row['util_percent'] for row in episode_rows], [25.0, 50.0, 75.0])
        self.assertEqual(iteration_row['mean_util'], 0.5)
        self.assertEqual(iteration_row['mean_items_packed'], 5.0)
        self.assertEqual(iteration_row['mean_reward'], 4.0)
        self.assertIsNone(iteration_row['mean_stability'])

    def test_eval_iteration_row_reports_mean_stability(self):
        agent = SimpleNamespace(ep_history=[([0.5], 1, 1.0, 3)])

        row = _training_iteration_row(
            agent, 0, 1, 'eval', [0.75, 0.25])

        self.assertEqual(row['iteration'], 'eval')
        self.assertEqual(row['mean_stability'], 0.5)

    def test_stability_row_matches_main_project_layout(self):
        baseline_row = {
            'iteration': 2,
            'episode': 3,
            'global_episode': 203,
            'items_packed': 8,
            'unity_status': 'completed',
            'unity_error': None,
            'unity_placements': 8,
            'unity_evaluated_steps': 8,
            'final_stability_score': 0.81,
            'final_tilt_stability_score': 0.9,
            'final_motion_stability_score': 0.72,
            'final_tipped_boxes': 1,
            'final_wobbling_boxes': 2,
            'final_unstable_boxes': 3,
            'placements_file': 'placements.jsonl',
            'stability_file': 'stability.json',
        }

        row = _training_stability_row(baseline_row)

        self.assertEqual(list(row), [
            'iteration', 'episode', 'global_episode',
            'unity_succeeded', 'unity_reward', 'stability_score'])
        self.assertTrue(row['unity_succeeded'])
        self.assertIsNone(row['unity_reward'])
        self.assertEqual(row['stability_score'], 0.81)

        baseline_row.update(unity_status='failed', final_stability_score=None)
        row = _training_stability_row(baseline_row)
        self.assertFalse(row['unity_succeeded'])
        self.assertIsNone(row['stability_score'])

    def test_episode_rows_add_config_seed_and_unity_columns_only_when_unity_ran(self):
        agent = SimpleNamespace(
            ep_history=[([0.25, 0.75], 2, 3.0, 9)],
            ep_meta=[{'runtime_seconds': 1.23456, 'episode_seed': 41, 'item_order_hash': 'abc'}],
        )
        config = {'implementation': 'baseline', 'unity_level': 1}

        plain = _training_episode_rows(agent, 0, 1, 'eval', config=config)[0]
        with_unity = _training_episode_rows(
            agent, 0, 1, 'eval', config=config,
            unity_rows=[{'episode': 0, 'unity_status': 'completed',
                         'final_stability_score': 0.9, 'final_tipped_boxes': 2}])[0]

        self.assertEqual(plain['implementation'], 'baseline')
        self.assertEqual(plain['episode_seed'], 41)
        self.assertEqual(plain['item_order_hash'], 'abc')
        self.assertEqual(plain['runtime_seconds'], 1.235)
        self.assertNotIn('stability_score', plain)
        self.assertTrue(with_unity['unity_succeeded'])
        self.assertEqual(with_unity['stability_score'], 0.9)
        self.assertEqual(with_unity['tipped_boxes'], 2)

    def test_excel_writer_uses_expected_paths_and_disables_index(self):
        dataframe = mock.Mock()
        pandas = SimpleNamespace(
            DataFrame=mock.Mock(return_value=dataframe))

        with mock.patch.dict('sys.modules', {'pandas': pandas}):
            _write_excel([{'iteration': 1}], TRAINING_EPISODES_WORKBOOK)

        pandas.DataFrame.assert_called_once_with([{'iteration': 1}])
        dataframe.to_excel.assert_called_once_with(
            TRAINING_EPISODES_WORKBOOK, index=False)
        self.assertEqual(
            os.path.basename(TRAINING_EPISODES_WORKBOOK),
            'training_episodes.xlsx',
        )
        self.assertEqual(
            os.path.basename(TRAINING_ITERATIONS_WORKBOOK),
            'training_iterations.xlsx',
        )
        self.assertEqual(
            os.path.basename(TRAINING_STABILITY_WORKBOOK),
            'training_stability.xlsx',
        )


if __name__ == '__main__':
    unittest.main()