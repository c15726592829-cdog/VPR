"""Transactional per-path sampling checkpoints with reproducible RNG coordinates."""
from contextlib import contextmanager
import hashlib
import json
import sqlite3

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import BIT_SCHEDULE
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import history_sha256
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.sampling_ledger import verify_cell, verify_step


EOS = frozenset((151645, 151643))
MAX_TOKENS = 1024


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Ledger:
    def __init__(self, path, binding, prompt, seed):
        self.prompt = tuple(prompt)
        require(len(seed) == 32 and hashlib.sha256(seed).hexdigest() == binding["seed_sha256"]
                and history_sha256(self.prompt) == binding["prefix_sha256"], "PATH_KEY_OR_SEED_MISMATCH")
        self.stream = RandomBits(seed, binding["namespace"], binding["prefix_sha256"],
                                 binding["batch"], binding["index"])
        self._targets=()
        self.db = sqlite3.connect(path, timeout=5., isolation_level=None)
        try:
            self.db.execute("PRAGMA journal_mode = WAL")
            self.db.execute("PRAGMA synchronous = FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id = 1), binding TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, offset INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS pending (
                    offset INTEGER PRIMARY KEY, logits_sha TEXT NOT NULL, cell TEXT, exhausted INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS tokens (offset INTEGER PRIMARY KEY, record TEXT NOT NULL);
            """)
            encoded = packed(binding)
            with self.transaction():
                self.db.execute("INSERT OR IGNORE INTO identity VALUES (1,?)", (encoded,))
                actual = self.db.execute("SELECT binding FROM identity WHERE id=1").fetchone()[0]
                require(actual == encoded, "IMMUTABLE_PATH_BINDING_MISMATCH")
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def state(self):
        results = self.db.execute("SELECT offset, record FROM tokens ORDER BY offset").fetchall()
        require([i for i,_ in results] == list(range(len(results))), "NONCONTIGUOUS_TOKEN_LEDGER")
        words = [json.loads(value) for _,value in results]
        targets = tuple(w["target"] for w in words)
        require(len(targets) <= MAX_TOKENS and not (set(targets[:-1]) & EOS), "INVALID_LEDGER_STOP")
        stopped = bool(targets) and (targets[-1] in EOS or len(targets) == MAX_TOKENS)
        cursor = words[-1]["certificate"]["bit_end"] if words else 0
        pending = self.db.execute("SELECT offset, logits_sha, cell, exhausted FROM pending").fetchall()
        require(not pending or (len(pending) == 1 and not stopped and pending[0][0] == len(words)),
                "FUTURE_OR_STALE_PENDING_ROW")
        return {"rows": words, "history": self.prompt + targets, "targets": targets, "cursor": cursor,
                "stopped": stopped, "pending": pending[0] if pending else None}

    def audit(self):
        state = self.state()
        seen, cursor = [], 0
        for i, row in enumerate(state["rows"]):
            verify_step(row, self.prompt, seen, i, self.stream, cursor)
            seen.append(row["target"])
            cursor = row["certificate"]["bit_end"]
        if state["pending"] is not None and state["pending"][2] is not None:
            verify_cell(json.loads(state["pending"][2]), self.stream, cursor)
        self._targets=state["targets"]
        return state

    def _tail(self):
        last=self.db.execute("SELECT offset,record FROM tokens ORDER BY offset DESC LIMIT 1").fetchone()
        row=json.loads(last[1]) if last else None
        n=last[0]+1 if last else 0
        cursor=row["certificate"]["bit_end"] if last else 0
        stopped=last is not None and (row["target"] in EOS or n==MAX_TOKENS)
        pending=self.db.execute("SELECT offset,logits_sha,cell,exhausted FROM pending").fetchone()
        require(pending is None or pending[0]==n,"FUTURE_OR_STALE_PENDING_ROW")
        return n,cursor,stopped,pending

    def reserve_forward(self, offset, maximum_requests):
        """Keep failed attempts in the request budget, including process loss."""
        with self.transaction():
            n,_,stopped,pending=self._tail()
            require(not stopped and offset==n, "UNPLANNED_FORWARD_POSITION")
            require(pending is None or not pending[3], "PREVIOUS_DRAW_EXHAUSTED_NO_REDRAW")
            used = self.db.execute("SELECT count(*) FROM requests").fetchone()[0]
            require(used < maximum_requests, "PATH_FORWARD_BUDGET_EXHAUSTED")
            self.db.execute("INSERT INTO requests(offset) VALUES (?)", (offset,))

    def bind_primal(self, offset, raw):
        sha = hashlib.sha256(raw).hexdigest()
        with self.transaction():
            n,_,stopped,pending=self._tail()
            require(not stopped and offset==n, "UNPLANNED_PRIMAL_POSITION")
            require(self.db.execute("SELECT 1 FROM requests WHERE offset=?",(offset,)).fetchone() is not None,
                    "UNRECORDED_FORWARD_REQUEST")
            if pending is None:
                self.db.execute("INSERT INTO pending(offset,logits_sha) VALUES (?,?)",(offset,sha))
            else:
                require(not pending[3] and pending[1] == sha, "RECOVERY_LOGITS_HASH_MISMATCH")
        return sha

    def checkpoint(self, offset, cell):
        with self.transaction():
            _,cursor,_,p=self._tail()
            require(p is not None and p[0] == offset and not p[3], "CHECKPOINT_WITHOUT_PENDING_PRIMAL")
            verify_cell(cell, self.stream, cursor)
            previous = json.loads(p[2]) if p[2] is not None else None
            if previous is None or cell["uniform_bits"] >= previous["uniform_bits"]:
                self.db.execute("UPDATE pending SET cell=? WHERE offset=?",(packed(cell),offset))

    def exhaust(self, offset):
        with self.transaction():
            *_,p=self._tail()
            require(p is not None and p[0] == offset and p[2] is not None
                    and json.loads(p[2])["uniform_bits"] == BIT_SCHEDULE[-1], "INVALID_UNRESOLVED_STOP")
            self.db.execute("UPDATE pending SET exhausted=1 WHERE offset=?",(offset,))

    def commit(self, offset, word):
        with self.transaction():
            n,cursor,stopped,p=self._tail()
            require(offset==n and not stopped, "DUPLICATE_OR_UNPLANNED_TOKEN")
            require(p is not None and p[0] == offset and p[2] is not None and not p[3]
                    and word["logits_sha256"] == p[1], "TOKEN_WITHOUT_MATCHING_PRIMAL")
            if len(self._targets)!=n:
                self.audit()
            verify_step(word, self.prompt, self._targets, offset, self.stream, cursor)
            stored = json.loads(p[2])
            require(all(word["certificate"][k] == v for k,v in stored.items()), "TOKEN_CHECKPOINT_MISMATCH")
            self.db.execute("INSERT INTO tokens VALUES (?,?)",(offset,packed(word)))
            self.db.execute("DELETE FROM pending WHERE offset=?",(offset,))
        self._targets+=(word["target"],)
