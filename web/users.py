"""
Access configuration: normally the only file you need to edit.

USERS: dummy email -> display name, access token, and the companies they may query.
Company names must match the folders under data/04_embeddings/ (see its manifest.json):
currently hdfc, intellect, reliance, tcs.

To change access, edit a user's "companies" list and restart the app:
  - swap:          ["hdfc"] -> ["tcs"]
  - grant several: ["hdfc", "tcs"]
  - grant all:     ALL
"""

ALL = ["hdfc", "intellect", "reliance", "tcs"]

USERS = {
    "alice@example.com": {"name": "Alice", "token": "alice-token-123", "companies": ["hdfc"]},
    "bob@example.com":   {"name": "Bob",   "token": "bob-token-456",   "companies": ["tcs", "intellect"]},
    "carol@example.com": {"name": "Carol", "token": "carol-token-789", "companies": ["reliance"]},
    "admin@example.com": {"name": "Admin", "token": "admin-token-000", "companies": ALL},
}
