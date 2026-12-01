"""SwanLab mirror for AsyncTBWriter.

Every ``add_scalar`` still goes to TensorBoard; values are buffered per step and
sent to SwanLab when the step advances (or on flush/close). All other writer
methods pass through unchanged.

Enabled with SWANLAB_ENABLE=1.
  SWANLAB_PROJECT   default OpenLET
  SWANLAB_RUN_NAME  default run_<timestamp>
  SWANLAB_MODE      cloud | local | disabled; default cloud when
                    SWANLAB_API_KEY is set, otherwise local
  SWANLAB_LOGDIR    default <output_dir>/swanlog
"""

import logging
import os
import time

logger = logging.getLogger(__name__)


class SwanLabMirror:
    def __init__(self, tb_writer, output_dir=None, config=None,
                 project=None, experiment_name=None, mode=None):
        self._tb = tb_writer
        self._buf = {}
        self._step = None
        self.enabled = False

        project = project or os.getenv("OPENLET_SWANLAB_PROJECT", "OpenLET")
        mode = mode or os.getenv("SWANLAB_MODE") or (
            "cloud" if os.getenv("SWANLAB_API_KEY") else "local"
        )
        experiment_name = experiment_name or os.getenv("OPENLET_SWANLAB_RUN_NAME") or (
            f"run_{time.strftime('%Y%m%d-%H%M%S')}"
        )
        logdir = os.getenv("OPENLET_SWANLAB_LOGDIR") or os.path.join(
            output_dir or ".", "swanlog"
        )

        try:
            import swanlab
            self._swanlab = swanlab
            swanlab.init(
                project=project,
                experiment_name=experiment_name,
                config=config or {},
                logdir=logdir,
                mode=mode,
            )
            self.enabled = True
            logger.info(
                "SwanLab enabled: project=%s run=%s mode=%s logdir=%s",
                project, experiment_name, mode, logdir,
            )
        except Exception:
            logger.exception(
                "SwanLab init failed (mode=%s); TensorBoard logging continues",
                mode,
            )

    def add_scalar(self, tag, scalar_value, global_step):
        self._tb.add_scalar(tag, scalar_value, global_step)
        if not self.enabled:
            return
        try:
            value = float(scalar_value)
            step = int(global_step)
        except (TypeError, ValueError):
            return
        if self._step is not None and step != self._step:
            self._flush()
        self._step = step
        self._buf[tag] = value

    def _flush(self):
        if not self._buf:
            return
        data, step = self._buf, self._step
        self._buf = {}
        try:
            self._swanlab.log(data, step=step)
        except Exception:
            logger.exception("SwanLab log failed at step %s", step)

    def flush(self):
        self._flush()
        self._tb.flush()

    def close(self):
        self._flush()
        if self.enabled:
            try:
                self._swanlab.finish()
            except Exception:
                logger.exception("SwanLab finish failed")
        self._tb.close()

    def __getattr__(self, name):
        return getattr(self._tb, name)
