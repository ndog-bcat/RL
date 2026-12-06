import csv
import json
from pathlib import Path
from threading import Lock


class CSVLog:
    def __init__(self, path, fields):
        self.file = Path(path).open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()
        self.lock = Lock()

    def write(self, row):
        with self.lock:
            self.writer.writerow(row)
            self.file.flush()

    def close(self):
        with self.lock:
            self.file.close()


class JSONLog:
    def __init__(self, path):
        self.file = Path(path).open('w', encoding='utf-8')
        self.lock = Lock()

    def write(self, row):
        with self.lock:
            self.file.write(json.dumps(row, ensure_ascii=False)+'\n')
            self.file.flush()

    def close(self):
        with self.lock:
            self.file.close()
