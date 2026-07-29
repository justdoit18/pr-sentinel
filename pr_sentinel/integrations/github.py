"""OPTIONAL GitHub layer. Nothing in the agent imports this module.

Kept isolated on purpose: the core is a function from a diff to a Markdown report.
Where the diff comes from and where the report goes are integration concerns, and
keeping them out of the graph is what makes the agent testable offline.
"""
from __future__ import annotations

from pr_sentinel.config import Settings, get_settings


def _client(cfg: Settings):
    try:
        from github import Github
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pip install PyGithub to use the GitHub layer") from exc
    if not cfg.github_token:
        raise RuntimeError("GITHUB_TOKEN is not set")
    return Github(cfg.github_token)


def fetch_pr_diff(repo: str, pr_number: int, cfg: Settings | None = None) -> tuple[str, str]:
    """Return (unified_diff, human_ref). Uses the .diff media type, no local clone."""
    import urllib.request

    cfg = cfg or get_settings()
    url = f"https://github.com/{repo}/pull/{pr_number}.diff"
    req = urllib.request.Request(url, headers={"User-Agent": "pr-sentinel"})
    if cfg.github_token:
        req.add_header("Authorization", f"Bearer {cfg.github_token}")
    with urllib.request.urlopen(req, timeout=30) as resp:   # noqa: S310 - fixed host
        diff = resp.read().decode("utf-8", errors="replace")
    return diff, f"{repo}#{pr_number}"


def post_review_comment(repo: str, pr_number: int, body: str, cfg: Settings | None = None) -> str:
    cfg = cfg or get_settings()
    pr = _client(cfg).get_repo(repo).get_pull(pr_number)
    comment = pr.create_issue_comment(body[:65000])
    return comment.html_url
