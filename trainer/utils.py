import torch

from datetime import datetime
import os
import time


def get_log_and_output_dir(output_dir, model_name):
    now = datetime.now()
    current_time = now.strftime("%m-%d-%H-%M-%S") + "-" + model_name

    if not os.path.exists(f"{output_dir}/{current_time}"):
        os.makedirs(f"{output_dir}/{current_time}")
    output_dir = f"{output_dir}/{current_time}"
    log = Log(f"{output_dir}/logs.txt")
    return log, output_dir


class Log:
    """
    日志类：
    - 终端 + 文件同时输出
    - 每行带 [墙钟时间 + 训练相对耗时]
    - 文件格式干净（不再带 tuple 的 ()/' '/,）
    - 用 with open 自动关闭文件，避免句柄泄漏
    """

    def __init__(self, log_path, time_key=True):
        self.path = log_path
        print("log path:", self.path)
        if time_key:
            self.path = self.path.replace(
                ".", "{}.".format(time.strftime("_%Y%m%d%H%M%S", time.localtime(time.time())))
            )
        print(self.path)

        # 记录 Log 创建时刻，用于计算相对耗时
        self._t0 = time.time()

        # 初始化文件头（覆盖写）
        with open(self.path, "w") as f:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                file=f,
            )
            print("****************开始记录*********************", file=f)

        print("log path:", self.path)
        print("****************开始记录*********************")

    def _elapsed_str(self) -> str:
        """返回从 Log 创建到现在的相对耗时，如 '0m03s' / '1h23m45s'。"""
        elapsed = time.time() - self._t0
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h}h{m:02d}m{s:02d}s"
        return f"{m}m{s:02d}s"

    def __call__(self, *content):
        # 把 *args 拼成干净一行，避免 tuple 的 ()/' '/,
        msg = " ".join(str(c) for c in content)

        # [HH:MM:SS +1h23m45s] xxx
        t1 = time.strftime("%H:%M:%S", time.localtime())
        line = f"[{t1} +{self._elapsed_str()}] {msg}"

        print(line)
        with open(self.path, "a+") as f:
            print(line, file=f)

    def clean(self):
        """清空日志文件（保留文件头）。"""
        with open(self.path, "w") as f:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                file=f,
            )
            print("****************开始记录*********************", file=f)


import numpy as np
import random
import os
def set_seed(seed):
     os.environ['PYTHONHASHSEED'] = str(seed)
     torch.manual_seed(seed)
     np.random.seed(seed)
     random.seed(seed)
     if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False