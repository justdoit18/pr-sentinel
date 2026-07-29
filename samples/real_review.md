<!-- A real run: python review.py --repo . --diff evals/cases/24_n_plus_one_in_auth.diff
     Model: nvidia/nemotron-3-super-120b-a12b:free via OpenRouter. Unedited. -->

# PR-Sentinel review - local:24_n_plus_one_in_auth.diff

The PR introduces a critical SQL injection vulnerability by interpolating user input into SQL strings, along with two severe performance issues: an N+1 query problem (executing a separate query per project) and an unbounded fetch of all projects. These changes replace a secure, efficient ORM method with inefficient and unsafe manual database access, requiring immediate refactoring to use parameterized queries and a single efficient query.

**1 file(s) changed** (+7/-1) - 2 blocker, 1 major

## Routing decision

| reviewer | ran | decided by | static score |
|---|:---:|---|---:|
| security | yes | rule | 7.25 |
| performance | yes | rule | 3.5 |
| style | yes | always | n/a |

*security: rule-fired (7.25) on sql.string_built_query @ app/api/permissions.py:24, path.auth @ app/api/permissions.py; performance: rule-fired (3.5) on perf.io_in_loop @ app/api/permissions.py:24, perf.full_scan @ app/api/permissions.py:23*

<details><summary>Static signals that drove this</summary>

- `input.untrusted` (w=1.0) app/api/permissions.py:21 - reads caller-controlled input: uid = request.args.get("user_id")
- `db.access` (w=0.75) app/api/permissions.py:23 - database access: for p in Project.objects.all():
- `sql.string_built_query` (w=2.0) app/api/permissions.py:24 - SQL query assembled by string formatting/concatenation: cur.execute(f"SELECT 1 FROM acl WHERE project={p.id} AND user={uid}")
- `sql.raw_statement` (w=1.25) app/api/permissions.py:24 - raw SQL statement in the diff: cur.execute(f"SELECT 1 FROM acl WHERE project={p.id} AND user={uid}")
- `path.auth` (w=1.5) app/api/permissions.py:- - security-sensitive path
- `path.edge` (w=0.75) app/api/permissions.py:- - request-handling path
- `perf.full_scan` (w=1.0) app/api/permissions.py:23 - unbounded fetch of a whole table/collection: for p in Project.objects.all():
- `perf.loop_added` (w=0.5) app/api/permissions.py:23 - for p in Project.objects.all():
- `perf.io_in_loop` (w=2.0) app/api/permissions.py:24 - I/O or query inside a loop (N+1): cur.execute(f"SELECT 1 FROM acl WHERE project={p.id} AND user={uid}")

</details>

## Findings

### Blocker (2)

- **[BLOCKER] SQL injection via user_id parameter**  
  `app/api/permissions.py`:24 - *security*  
  The function visible_projects reads the 'user_id' parameter from request.args and directly interpolates it into an SQL query string via f-string on line 24. This allows an attacker to inject arbitrary SQL by controlling the user_id parameter, potentially leading to unauthorized data access or database manipulation.

  > **Suggested fix:** Replace the f-string with a parameterized query using placeholders, e.g., cur.execute('SELECT 1 FROM acl WHERE project=%s AND user=%s', (p.id, uid)).
- **[BLOCKER] N+1 query problem in visible_projects function**  
  `app/api/permissions.py`:24 - *performance*  
  The function iterates over all projects and for each project executes a separate SQL query to check user access. This results in O(N) queries where N is the number of projects, which is inefficient and does not scale. The original implementation used a single efficient query via the ORM's visible_to method.

  > **Suggested fix:** Refactor to use a single query that joins the projects and ACL tables, or use the ORM's visible_to method if it is available and efficient. Alternatively, if the visible_to method is not available, consider using a single query with a JOIN or IN clause.

### Major (1)

- **[MAJOR] Unbounded fetch of all projects**  
  `app/api/permissions.py`:23 - *performance*  
  The function fetches all projects from the database without any filtering, which may cause high memory usage and slow response if the projects table is large. The original implementation used a filtered queryset (visible_to) that likely limited the results to projects the user has access to.

  > **Suggested fix:** Restore the use of the visible_to method or implement a filtered queryset to limit the projects fetched to those the user has access to.

## Run cost

| node | model | latency | prompt tok | completion tok | source |
|---|---|---:|---:|---:|---|
| ingest | - | 0.00s | 0 | 0 | live |
| retrieve | - | 14.19s | 0 | 0 | live |
| supervisor:gate | - | 0.00s | 0 | 0 | live |
| security | nvidia/nemotron-3-super-120b-a12b:free | 13.98s | 2298 | 1128 | live |
| performance | nvidia/nemotron-3-super-120b-a12b:free | 29.09s | 2212 | 3735 | live |
| style | nvidia/nemotron-3-super-120b-a12b:free | 64.32s | 2128 | 4000 | error |
| verify:grounding | - | 0.00s | 0 | 0 | live |
| aggregator | nvidia/nemotron-3-super-120b-a12b:free | 18.43s | 1027 | 2779 | live |
| **total** | | **140.01s** | | **19307** | |

## Warnings

- style: unparseable output (output truncated at 4000 tokens before the JSON closed. Raise PRS_LLM_MAX_TOKENS (try 4000) or set PRS_REASONING_EFFORT=low.)

---
*Generated by PR-Sentinel. First-pass reviewer - not a substitute for human review.*