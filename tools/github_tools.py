"""GitHub integration tools (branch, commit, PR, read)."""

import os

from github import Github


def github_create_pr(repo: str, branch: str, title: str, body: str) -> str:
    """Create a GitHub pull request and return its URL."""
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is not set; cannot create a pull request.")
    github_client = Github(token)
    repository = github_client.get_repo(repo)
    pull_request = repository.create_pull(title=title, body=body, head=branch, base="main")
    return pull_request.html_url


def github_read_file(repo: str, path: str) -> str:
    """Read a file from a GitHub repository and return its content."""
    github_client = Github(os.getenv("GITHUB_TOKEN") or "")
    file_content = github_client.get_repo(repo).get_contents(path)
    if isinstance(file_content, list):
        file_content = file_content[0]
    raw = file_content.content
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)
