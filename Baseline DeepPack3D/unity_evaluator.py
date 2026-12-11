import concurrent.futures
import json
import os
import queue
import subprocess
import time


def summarize_stability(data):
    """Final-state stability, tilt and drift metrics from a Unity result (all None if the sim produced nothing)."""
    steps = data.get('steps') or []
    final = steps[-1] if steps else {}
    boxes = final.get('box_results') or []
    return {
        'stability_score': data.get('final_stability_score'),
        'tilt_stability_score': data.get('final_tilt_stability_score'),
        'motion_stability_score': data.get('final_motion_stability_score'),
        'num_boxes': final.get('num_boxes'),
        'tipped_boxes': final.get('num_tipped_boxes'),
        'wobbling_boxes': final.get('num_wobbling_boxes'),
        'unstable_boxes': final.get('num_unstable_boxes'),
        'mean_tilt_deg': final.get('mean_tilt_angle_degrees'),
        'max_tilt_deg': max((b.get('tilt_angle_degrees', 0.0) for b in boxes), default=None),
        'max_drift': max((b.get('recent_drift', 0.0) for b in boxes), default=None),
    }


class UnityEvaluator:
    def __init__(self, exe_path, placements_dir, max_parallel=1, timeout=600):
        self.exe_path = os.path.abspath(exe_path)
        if not os.access(self.exe_path, os.X_OK):
            raise FileNotFoundError(f'Unity executable not found or not executable: {self.exe_path}')
        self.placements_dir = os.path.abspath(placements_dir)
        self.timeout = timeout
        os.makedirs(self.placements_dir, exist_ok=True)

        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_parallel)
        self._futures = []
        self._result_queue = queue.Queue()

    def submit(self, placements, episode_id):
        future = self._pool.submit(
            self._run, list(placements), int(episode_id))
        self._futures.append(future)
        return future

    def _run(self, placements, episode_id):
        input_path = os.path.join(
            self.placements_dir, f'placements_ep{episode_id}.jsonl')
        output_path = os.path.join(
            self.placements_dir, f'stability_ep{episode_id}.json')
        result = {
            'episode_id': episode_id,
            'status': 'failed',
            'error': None,
            'placements_file': input_path,
            'stability_file': output_path,
            'placements_count': len(placements),
            'stability': None,
            'runtime_seconds': None,
        }
        started = time.time()

        try:
            with open(input_path, 'w') as file:
                for placement in placements:
                    file.write(json.dumps(placement) + '\n')

            process = subprocess.run(
                [
                    self.exe_path,
                    '-batchmode',
                    '-nographics',
                    '-headlessEval',
                    '-input', input_path,
                    '-output', output_path,
                ],
                capture_output=True,
                timeout=self.timeout,
            )

            if process.returncode != 0:
                stderr = process.stderr.decode('utf-8', errors='replace')
                result['error'] = (
                    f'Unity exited with code {process.returncode}: '
                    f'{stderr[:500]}')
            elif not os.path.exists(output_path):
                result['error'] = 'Unity completed without writing a result file'
            else:
                with open(output_path) as file:
                    result['stability'] = json.load(file)
                result['status'] = 'completed'
        except subprocess.TimeoutExpired:
            result['status'] = 'timeout'
            result['error'] = f'Unity timed out after {self.timeout} seconds'
        except Exception as error:
            result['error'] = str(error)

        result['runtime_seconds'] = round(time.time() - started, 2)
        self._result_queue.put(result)
        if result['status'] != 'completed':
            print(
                f"[Unity] episode {episode_id}: {result['status']}: "
                f"{result['error']}")
        return result

    def wait_all(self, timeout=None):
        concurrent.futures.wait(self._futures, timeout=timeout)
        self._futures.clear()

    def wait_started(self, poll_seconds=0.5):
        """Block until every submitted simulation has begun running (or finished), without waiting for them to end."""
        while any(not (f.running() or f.done()) for f in self._futures):
            time.sleep(poll_seconds)
        self._futures = [f for f in self._futures if not f.done()]

    def drain(self):
        results = []
        while True:
            try:
                results.append(self._result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def shutdown(self, wait=True):
        self._pool.shutdown(wait=wait, cancel_futures=not wait)