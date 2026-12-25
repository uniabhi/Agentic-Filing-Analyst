"""One bounded local worker. Persist transitions and results before exposing them."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from threading import Lock
from uuid import uuid4

from filelock import FileLock

from .schemas import Run


class Missing(Exception):
    pass


class Conflict(Exception):
    pass


class Busy(Exception):
    pass


class Jobs:
    def __init__(self, root, capacity=4):
        self.root = root
        self.capacity = capacity
        self.mutex = Lock()

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.root / "runs.sqlite")) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    @contextmanager
    def start(self, restore):
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(self.root / "server.lock", timeout=0), ThreadPoolExecutor(1) as worker:
            self.worker = worker
            with self.db() as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS runs(
                        id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL,
                        status TEXT NOT NULL, payload TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS events(
                        seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL, status TEXT NOT NULL);
                    CREATE INDEX IF NOT EXISTS by_run ON events(run_id, seq);
                """)
                unfinished = db.execute(
                    "SELECT * FROM runs WHERE status IN ('queued','running')").fetchall()
            for row in unfinished:
                run = Run(run_id=row["id"], kind=row["kind"], status="interrupted")
                if run.kind == "research":
                    try:
                        run = restore(row["owner"], run.run_id)
                    except Exception:
                        pass
                self.write(row["owner"], run)
            yield

    def write(self, owner, run):
        with self.db() as db:
            result = db.execute("""INSERT INTO runs VALUES (?,?,?,?,?) ON CONFLICT(id)
                DO UPDATE SET status=excluded.status, payload=excluded.payload
                WHERE runs.owner=excluded.owner""",
                       (run.run_id, owner, run.kind, run.status, run.model_dump_json()))
            if result.rowcount != 1:
                raise Conflict
            db.execute("INSERT INTO events(run_id,status) VALUES (?,?)", (run.run_id, run.status))

    def read(self, owner, run_id):
        with self.db() as db:
            row = db.execute("SELECT payload FROM runs WHERE id=? AND owner=?",
                             (run_id, owner)).fetchone()
        if row is None:
            raise Missing
        return Run.model_validate_json(row["payload"])

    def recent(self, owner):
        """List lightweight summaries without returning reports or approval digests."""
        with self.db() as db:
            return db.execute("""
                SELECT id, kind, status,
                       json_extract(payload,'$.review.expires_at') AS expires,
                       json_extract(payload,'$.report.ticker') AS ticker,
                       json_extract(payload,'$.report.old_period') AS previous,
                       json_extract(payload,'$.report.new_period') AS current_period,
                       coalesce(json_extract(payload,'$.review.scope.tasks'),
                                json_extract(payload,'$.report.scope.tasks')) AS tasks
                FROM runs WHERE owner=? ORDER BY rowid DESC LIMIT 20
            """, (owner,)).fetchall()

    def events(self, owner, run_id, after):
        with self.db() as db:
            return db.execute("""SELECT seq,events.status FROM events JOIN runs ON runs.id=run_id
                                WHERE run_id=? AND owner=? AND seq>? ORDER BY seq""",
                              (run_id, owner, after)).fetchall()

    def _work(self, owner, queued, job):
        running = queued.model_copy(update={"status": "running"})
        self.write(owner, running)
        try:
            finished = job(queued.run_id)
        except Exception:
            # Provider and filesystem errors must never become progress messages.
            finished = running.model_copy(update={"status": "failed"})
        self.write(owner, finished)

    def enqueue(self, owner, job, *, request_id=None, preflight=None):
        with self.mutex:
            if request_id:
                previous = self.read(owner, request_id)
                if previous.kind != "research" or previous.status != "pending":
                    raise Conflict
                preflight()
            with self.db() as db:
                active = db.execute(
                    "SELECT COUNT(*) FROM runs WHERE status IN ('queued','running')").fetchone()[0]
            if active >= self.capacity:
                raise Busy
            run = Run(run_id=request_id or str(uuid4()), status="queued",
                      kind="research" if request_id else "comparison")
            self.write(owner, run)
            self.worker.submit(self._work, owner, run, job)
            return run
