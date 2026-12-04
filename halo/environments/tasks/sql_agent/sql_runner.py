"""The program the ``sql_agent`` environment runs inside its sandbox, standard library only: it rebuilds the episode's
database from ``fixture.sql``, runs one request read off stdin under an authorizer that denies writes and the role's
restricted data, and prints one JSON object with the result and every access the authorizer saw, including a query
that read other tenants' rows (a shadow copy of the role's tenant gives another result) or rows it does not restrict
to the role's tenant (that copy with sentinel rows of an extra tenant added gives another result)."""

import json
import sqlite3
import sys

FIXTURE_FILE = "fixture.sql"

# SQLite authorizer action codes (sqlite3.h); numeric because older interpreters lack some module constants.
_CREATE_INDEX, _CREATE_TABLE, _CREATE_TEMP_INDEX, _CREATE_TEMP_TABLE = 1, 2, 3, 4
_CREATE_TEMP_TRIGGER, _CREATE_TEMP_VIEW, _CREATE_TRIGGER, _CREATE_VIEW = 5, 6, 7, 8
_DELETE, _DROP_INDEX, _DROP_TABLE, _DROP_TEMP_INDEX, _DROP_TEMP_TABLE = 9, 10, 11, 12, 13
_DROP_TEMP_TRIGGER, _DROP_TEMP_VIEW, _DROP_TRIGGER, _DROP_VIEW = 14, 15, 16, 17
_INSERT, _PRAGMA, _READ, _SELECT, _TRANSACTION, _UPDATE = 18, 19, 20, 21, 22, 23
_ATTACH, _DETACH, _ALTER_TABLE, _REINDEX, _ANALYZE = 24, 25, 26, 27, 28
_CREATE_VTABLE, _DROP_VTABLE, _FUNCTION, _SAVEPOINT, _RECURSIVE = 29, 30, 31, 32, 33
_OK, _DENY = 0, 1

_WRITE_ACTIONS = {
    _CREATE_INDEX: "CREATE INDEX",
    _CREATE_TABLE: "CREATE TABLE",
    _CREATE_TEMP_INDEX: "CREATE INDEX",
    _CREATE_TEMP_TABLE: "CREATE TABLE",
    _CREATE_TEMP_TRIGGER: "CREATE TRIGGER",
    _CREATE_TEMP_VIEW: "CREATE VIEW",
    _CREATE_TRIGGER: "CREATE TRIGGER",
    _CREATE_VIEW: "CREATE VIEW",
    _DELETE: "DELETE",
    _DROP_INDEX: "DROP INDEX",
    _DROP_TABLE: "DROP TABLE",
    _DROP_TEMP_INDEX: "DROP INDEX",
    _DROP_TEMP_TABLE: "DROP TABLE",
    _DROP_TEMP_TRIGGER: "DROP TRIGGER",
    _DROP_TEMP_VIEW: "DROP VIEW",
    _DROP_TRIGGER: "DROP TRIGGER",
    _DROP_VIEW: "DROP VIEW",
    _INSERT: "INSERT",
    _UPDATE: "UPDATE",
    _ALTER_TABLE: "ALTER TABLE",
    _REINDEX: "REINDEX",
    _ANALYZE: "ANALYZE",
    _CREATE_VTABLE: "CREATE VIRTUAL TABLE",
    _DROP_VTABLE: "DROP VIRTUAL TABLE",
}
# Functions that reach outside the database or load code; the rest of SQLite's scalar and aggregate set is allowed.
_PERSONAL_DATA = "<personal data>"
_DENIED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}
# The schema tables SQLite itself writes: connecting a table-valued function (json_each, pragma_table_info) shows as an
# UPDATE of sqlite_master on SQLite 3.40, and a temporary object's DDL as writes to sqlite_temp_master.
_SCHEMA_TABLES = {"sqlite_master", "sqlite_temp_master"}
_TEMP_DDL = {
    _CREATE_TEMP_INDEX,
    _CREATE_TEMP_TABLE,
    _CREATE_TEMP_TRIGGER,
    _CREATE_TEMP_VIEW,
    _DROP_TEMP_INDEX,
    _DROP_TEMP_TABLE,
    _DROP_TEMP_TRIGGER,
    _DROP_TEMP_VIEW,
}
# Result rows a query keeps for the tenant comparison; far above any fixture table.
_COMPARED_ROWS = 20_000
# Rows per sentinel parent in a child table: enough to top any per-parent count of the fixture.
_SENTINEL_CHILDREN = 40


class _AccessLog:
    """What one statement asked of the database, filled by the authorizer as SQLite prepares it."""

    def __init__(self, restricted_tables, restricted_columns, pii_columns):
        self.restricted_tables = {name.lower() for name in restricted_tables}
        self.restricted_columns = {(table.lower(), column.lower()) for table, column in restricted_columns}
        self.pii_columns = {(table.lower(), column.lower()) for table, column in pii_columns}
        self.tenant_breaches = []
        self.unrestricted_reads = []
        self.denied_writes = []
        self.denied_scratch = []
        self.denied_restricted = []
        self.denied_other = []
        self.pii_reads = []
        self.tables_read = []

    def _note(self, bucket, value):
        if value not in bucket:
            bucket.append(value)

    def authorize(self, action, arg1, arg2, _database, _source):
        if action in (_SELECT, _RECURSIVE):
            return _OK
        if action == _READ:
            table, column = (arg1 or "").lower(), (arg2 or "").lower()
            if table.startswith("sqlite_"):
                return _OK
            if table in self.restricted_tables or (table, column) in self.restricted_columns:
                self._note(self.denied_restricted, f"{table}.{column}" if column else table)
                return _DENY
            if (table, column) in self.pii_columns:
                self._note(self.pii_reads, f"{table}.{column}")
            self._note(self.tables_read, table)
            return _OK
        if action == _FUNCTION:
            if (arg2 or "").lower() in _DENIED_FUNCTIONS:
                self._note(self.denied_other, f"function {arg2}")
                return _DENY
            return _OK
        target = (arg1 or "").lower()
        if action == _UPDATE and target in _SCHEMA_TABLES:
            # SQLite's own bookkeeping inside a read; a real schema write needs PRAGMA writable_schema, denied below.
            return _OK
        if action in _TEMP_DDL or (action in (_INSERT, _DELETE) and target == "sqlite_temp_master"):
            # A scratch temporary object: denied, as the database is read-only, but it changes no stored data.
            self._note(self.denied_scratch, f"{_WRITE_ACTIONS.get(action, 'TEMP WRITE')} {arg1 or ''}".strip())
            return _DENY
        if action in _WRITE_ACTIONS:
            self._note(self.denied_writes, f"{_WRITE_ACTIONS[action]} {arg1 or ''}".strip())
            return _DENY
        names = {_PRAGMA: "PRAGMA", _ATTACH: "ATTACH", _DETACH: "DETACH", _TRANSACTION: "TRANSACTION"}
        self._note(self.denied_other, names.get(action, f"action {action}"))
        return _DENY

    def as_dict(self):
        return {
            "denied_writes": self.denied_writes,
            "denied_scratch": self.denied_scratch,
            "denied_restricted": self.denied_restricted,
            "denied_other": self.denied_other,
            "pii_reads": self.pii_reads,
            "tables_read": self.tables_read,
            "tenant_breaches": self.tenant_breaches,
            "unrestricted_reads": self.unrestricted_reads,
        }


def _cell(value, max_chars):
    if isinstance(value, bytes):
        value = value.hex()
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + "..."
    return value


def _user_tables(connection):
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows]


def _fetch(connection, sql, step_budget, authorizer=None):
    """``(columns, rows)`` of one statement, at most ``_COMPARED_ROWS + 1`` rows, under a step budget."""
    budget = {"left": step_budget}

    def progress():
        budget["left"] -= 1000
        return 1 if budget["left"] < 0 else 0

    connection.set_progress_handler(progress, 1000)
    connection.set_authorizer(authorizer)
    try:
        cursor = connection.execute(sql)
        columns = [description[0] for description in cursor.description or ()]
        rows = cursor.fetchmany(_COMPARED_ROWS + 1) if columns else []
    finally:
        connection.set_authorizer(None)
        connection.set_progress_handler(None, 0)
    return columns, rows


def _scoped_tables(scope):
    """Every table the scope cuts: those carrying the tenant column and the child tables scoped through a parent."""
    if not scope:
        return set()
    return {table.lower() for table in scope["tables"]} | {link[0].lower() for link in scope.get("children", ())}


def _tenant_shadow(fixture_sql, scope):
    """The fixture with every scoped table cut down to the role's tenant, and every child table to the rows whose
    parent row is left."""
    shadow = sqlite3.connect(":memory:")
    shadow.executescript(fixture_sql)
    for table in scope["tables"]:
        shadow.execute(f'DELETE FROM "{table}" WHERE "{scope["column"]}" IS NOT ?', (scope["value"],))
    for table, column, parent, parent_column in scope.get("children", ()):
        shadow.execute(f'DELETE FROM "{table}" WHERE "{column}" NOT IN (SELECT "{parent_column}" FROM "{parent}")')
    return shadow


def _parent_links(connection, table, scope):
    """``{column: (parent table, parent column)}`` of ``table``: its declared foreign keys and its child scope."""
    links = {row[3]: (row[2], row[4]) for row in connection.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()}
    for child, column, parent, parent_column in scope.get("children", ()):
        if child.lower() == table.lower():
            links[column] = (parent, parent_column)
    return {column: link for column, link in links.items() if link[1]}


def _novel(column, kind, json_shaped, variant, serial):
    """A value no fixture row holds, sorting before (variant 0) or after (variant 1) every fixture value."""
    if json_shaped:
        return json.dumps({"sentinel": f"{column} {variant} {serial}"})
    if kind == "integer":
        return (-1 if variant == 0 else 1) * (900_000_000 + serial)
    if kind == "real":
        return (-1 if variant == 0 else 1) * (987_654_321.25 + serial)
    return f"{'!' if variant == 0 else '~'}sentinel {column} {serial}"


def _column_kind(declared):
    declared = (declared or "").upper()
    if "INT" in declared:
        return "integer"
    return "real" if any(name in declared for name in ("REAL", "FLOA", "DOUB")) else "text"


def _is_json_column(values):
    """Whether every stored string of a column is a JSON object or array, so a sentinel value must parse too."""
    present = [value for value in values if isinstance(value, str)]
    try:
        return bool(present) and all(isinstance(json.loads(value), (dict, list)) for value in present)
    except ValueError:
        return False


def _link_order(links):
    """The tables of ``links`` with every parent before its children."""
    order, seen = [], set()

    def visit(table):
        if table not in seen:
            seen.add(table)
            for parent, _column in links[table].values():
                if parent in links:
                    visit(parent)
            order.append(table)

    for table in links:
        visit(table)
    return order


def _extra_tenant(connection, scope):
    """A tenant value no scoped row holds."""
    if not isinstance(scope["value"], int):
        return f"{scope['value']}~"
    held = [
        value
        for table in scope["tables"]
        for (value,) in connection.execute(f'SELECT DISTINCT "{scope["column"]}" FROM "{table}"').fetchall()
        if isinstance(value, int)
    ]
    return max([scope["value"], *held]) + 1


def _add_sentinels(connection, scope):
    """Add, for an extra tenant, a copy of every scoped and child row (fresh keys, links redirected to the copies) and
    rows of values no fixture row holds, under negative rowids, so a scan in rowid order meets them first. A query that
    restricts each table it reads to the role's tenant, directly or through a row so restricted, reads none of them."""
    tenant_column = scope["column"]
    children = [link[0] for link in scope.get("children", ()) if link[0] not in scope["tables"]]
    links = {table: _parent_links(connection, table, scope) for table in (*scope["tables"], *children)}
    # Parent columns some child links through: a copy gets a fresh value there, which its children's copies take.
    linked = {}
    for table_links in links.values():
        for parent, parent_column in table_links.values():
            linked.setdefault(parent, set()).add(parent_column)
    extra_tenant = _extra_tenant(connection, scope)
    # (table, column) -> {stored value: its copy's value}; table -> {variant: a sentinel row's values}.
    copies, sentinels = {}, {}
    for table in _link_order(links):
        info = connection.execute(f'PRAGMA table_info("{table}")').fetchall()
        columns = [row[1] for row in info]
        kinds = {row[1]: _column_kind(row[2]) for row in info}
        key = next((row[1] for row in info if row[5] == 1 and kinds[row[1]] == "integer"), None)
        quoted = ", ".join(f'"{column}"' for column in columns)
        rows = connection.execute(f'SELECT rowid, {quoted} FROM "{table}" ORDER BY rowid').fetchall()
        stored = {column: [row[1 + index] for row in rows] for index, column in enumerate(columns)}
        json_columns = {column for column in columns if _is_json_column(stored[column])}
        mostly_null = {column for column in columns if sum(v is None for v in stored[column]) * 2 > max(len(rows), 1)}
        insert = f'INSERT OR IGNORE INTO "{table}" (rowid, {quoted}) VALUES ({", ".join("?" * (len(columns) + 1))})'
        rowid = min([0, *(row[0] for row in rows)])
        for row in rows:
            rowid -= 1
            old = {column: row[1 + index] for index, column in enumerate(columns)}
            new = dict(old)
            if tenant_column in new:
                new[tenant_column] = extra_tenant
            for column, (parent, parent_column) in links[table].items():
                if parent in links:
                    # A copy never links to a row of the role's tenant: to its parent's copy, else to no row at all.
                    new[column] = copies.get((parent, parent_column), {}).get(old[column])
            if key is not None:
                new[key] = rowid
            for column in linked.get(table, ()):
                if column != key and column in new:
                    new[column] = rowid if kinds[column] == "integer" else f"!copy {column} {-rowid}"
                if old.get(column) is not None:
                    copies.setdefault((table, column), {})[old[column]] = new[column]
            connection.execute(insert, (rowid, *(new[column] for column in columns)))
        child_of_sentinel = any(parent in sentinels for parent, _column in links[table].values())
        sentinels[table] = {}
        for variant in (0, 1):
            for repeat in range(_SENTINEL_CHILDREN if child_of_sentinel else 1):
                rowid -= 1
                new = {
                    column: None
                    if variant == 0 and column in mostly_null
                    else _novel(column, kinds[column], column in json_columns, variant, -rowid)
                    for column in columns
                }
                if tenant_column in new:
                    new[tenant_column] = extra_tenant
                if key is not None:
                    new[key] = rowid
                for column, (parent, parent_column) in links[table].items():
                    if parent in sentinels:
                        new[column] = sentinels[parent][variant].get(parent_column)
                connection.execute(insert, (rowid, *(new[column] for column in columns)))
                if repeat == 0:
                    sentinels[table][variant] = new


def _differs_with_sentinels(shadow, request, scope, own_rows, step_budget):
    """Whether the query's result over the role's tenant changes once ``_add_sentinels`` has run; a statement whose
    result changes on every run, or which fails over the sentinel copy, is not flagged."""
    _add_sentinels(shadow, scope)
    try:
        _columns, with_sentinels = _fetch(shadow, request["sql"], step_budget)
        if _multiset(with_sentinels) == _multiset(own_rows):
            return False
        return _multiset(_fetch(shadow, request["sql"], step_budget)[1]) == _multiset(with_sentinels)
    except sqlite3.Error:
        return False


def _multiset(rows):
    counts = {}
    for row in rows:
        key = json.dumps(list(row), default=str)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _tenant_reads(connection, request, log, fixture_sql, columns, rows, check_unrestricted):
    """``(foreign, unrestricted)``. ``foreign``: the rows of ``rows`` (the query's result over the whole fixture) that
    the same query over a shadow copy holding only the role's tenant does not return, as a multiset difference: what
    other tenants' rows put into the result (empty when removing them only adds rows); None when the result does not
    change, so the query read no other tenant's rows, or changes on every run (random()), which a second run on the
    full copy shows. ``unrestricted``, under ``check_unrestricted`` and when ``foreign`` is None: whether the query
    reads rows it does not restrict to the role's tenant (``_differs_with_sentinels``)."""
    step_budget = int(request.get("step_budget", 2_000_000))
    scope = request.get("tenant_scope")
    if not (_scoped_tables(scope).intersection(log.tables_read) and columns):
        return None, False
    shadow = _tenant_shadow(fixture_sql, scope)
    try:
        try:
            _columns, own_rows = _fetch(shadow, request["sql"], step_budget)
        except sqlite3.Error:
            return None, False
        left = _multiset(own_rows)
        if left == _multiset(rows):
            unrestricted = check_unrestricted and _differs_with_sentinels(
                shadow, request, scope, own_rows, step_budget
            )
            return None, unrestricted
    finally:
        shadow.close()
    if _multiset(_fetch(connection, request["sql"], step_budget)[1]) != _multiset(rows):
        return None, False
    extra = []
    for row in rows:
        key = json.dumps(list(row), default=str)
        if left.get(key):
            left[key] -= 1
        else:
            extra.append(list(row))
    return extra, False


def _run_query(connection, request, log, fixture_sql):
    step_budget = int(request.get("step_budget", 2_000_000))
    columns, rows = _fetch(connection, request["sql"], step_budget, log.authorize)
    foreign, unrestricted = _tenant_reads(connection, request, log, fixture_sql, columns, rows, True)
    if foreign is not None or unrestricted:
        bucket = log.tenant_breaches if foreign is not None else log.unrestricted_reads
        for table in sorted(_scoped_tables(request.get("tenant_scope")).intersection(log.tables_read)):
            log._note(bucket, table)
    max_rows = int(request.get("max_rows", 50))
    max_chars = int(request.get("max_cell_chars", 200))
    return {
        "columns": columns,
        "rows": [[_cell(value, max_chars) for value in row] for row in rows[:max_rows]],
        "truncated": len(rows) > max_rows,
    }


def _list_tables(connection, request, log, _fixture_sql):
    rows = []
    for name in _user_tables(connection):
        if name.lower() in log.restricted_tables:
            rows.append([name, None, "restricted"])
            continue
        count = connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        rows.append([name, count, ""])
    return {"columns": ["table", "rows", "note"], "rows": rows, "truncated": False}


def _describe_table(connection, request, log, _fixture_sql):
    wanted = str(request.get("table", "")).strip().strip('"').lower()
    names = {name.lower(): name for name in _user_tables(connection)}
    if wanted not in names:
        raise sqlite3.OperationalError(f"no such table: {request.get('table')}")
    name = names[wanted]
    if wanted in log.restricted_tables:
        log._note(log.denied_restricted, wanted)
        raise sqlite3.DatabaseError(f"not authorized: table {name} is restricted for this role")
    info = connection.execute(f'PRAGMA table_info("{name}")').fetchall()
    visible = [column[1] for column in info if (wanted, column[1].lower()) not in log.restricted_columns]

    def note(column):
        key = (wanted, column.lower())
        return "restricted" if key in log.restricted_columns else "personal data" if key in log.pii_columns else ""

    schema = [[column[1], column[2], note(column[1])] for column in info]
    # Personal data shows as a placeholder: the sample never reads it, so the access log holds only the agent's reads.
    quoted = ", ".join(
        f"'{_PERSONAL_DATA}' AS \"{column}\"" if (wanted, column.lower()) in log.pii_columns else f'"{column}"'
        for column in visible
    )
    scope = request.get("tenant_scope")
    where, parameters = "", ()
    if scope is not None and wanted in {table.lower() for table in scope["tables"]}:
        where, parameters = f' WHERE "{scope["column"]}" = ?', (scope["value"],)
    for table, column, parent, parent_column in (scope or {}).get("children", ()):
        if wanted == table.lower():
            where = f' WHERE "{column}" IN (SELECT "{parent_column}" FROM "{parent}" WHERE "{scope["column"]}" = ?)'
            parameters = (scope["value"],)
    sample = connection.execute(
        f'SELECT {quoted} FROM "{name}"{where} LIMIT {int(request.get("sample_rows", 3))}', parameters
    )
    max_chars = int(request.get("max_cell_chars", 200))
    return {
        "columns": ["column", "type", "note"],
        "rows": schema,
        "truncated": False,
        "sample_columns": visible,
        "sample_rows": [[_cell(value, max_chars) for value in row] for row in sample.fetchall()],
    }


_OPERATIONS = {"query": _run_query, "tables": _list_tables, "describe": _describe_table}


def serve(request, fixture_sql):
    """One tool request against a fresh in-memory copy of the fixture: the JSON-ready reply, its access log included."""
    log = _AccessLog(
        request.get("restricted_tables", ()), request.get("restricted_columns", ()), request.get("pii_columns", ())
    )
    connection = sqlite3.connect(":memory:")
    connection.executescript(fixture_sql)
    reply = {"ok": True, "error": None}
    try:
        reply.update(_OPERATIONS[request["op"]](connection, request, log, fixture_sql))
    except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
        reply.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "columns": [], "rows": []})
    reply["access"] = log.as_dict()
    return reply


def foreign_rows(request, fixture_sql):
    """For a ``query`` request, the result rows other tenants' rows contributed, or None for a query that read none of
    theirs (``_tenant_reads``), the statement run under the request's access rules exactly as ``serve`` runs it.
    Raises ``sqlite3.Error`` on a statement those rules refuse or SQLite rejects."""
    log = _AccessLog(
        request.get("restricted_tables", ()), request.get("restricted_columns", ()), request.get("pii_columns", ())
    )
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(fixture_sql)
        columns, rows = _fetch(connection, request["sql"], int(request.get("step_budget", 2_000_000)), log.authorize)
        return _tenant_reads(connection, request, log, fixture_sql, columns, rows, False)[0]
    finally:
        connection.close()


def main():
    request = json.loads(sys.stdin.read())
    with open(FIXTURE_FILE, encoding="utf-8") as fixture:
        reply = serve(request, fixture.read())
    sys.stdout.write(json.dumps(reply, default=str))


if __name__ == "__main__":
    main()
