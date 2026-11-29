"""Web UI for the earnings-call RAG with per-user company access. Run: python web/app.py"""
import os

from flask import Flask, redirect, render_template, request, session, url_for

import access_graph as rag
from users import USERS

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-secret")


def current_user():
    email = session.get("email")
    if email not in USERS or "thread_id" not in session:   # not logged in, or removed from config
        session.clear()
        return None
    return email


@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        if rag.authenticate(email, request.form.get("token", "")):
            session["email"] = email
            session["thread_id"] = rag.new_thread_id(email)
            return redirect(url_for("chat"))
        error = "Invalid email or token."
    return render_template("login.html", error=error, users=USERS)


@app.route("/chat", methods=["GET", "POST"])
def chat():
    email = current_user()
    if not email:
        return redirect(url_for("login"))
    user = USERS[email]

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        company = request.form.get("company") or None
        if company not in (None, *user["companies"]):
            return "Forbidden company", 403
        session["company"] = company
        if query:
            try:
                rag.answer(email, query, session["thread_id"], company)
            except Exception as e:   # surface API/config errors in the page instead of a 500
                session["error"] = f"{type(e).__name__}: {e}"
        return redirect(url_for("chat"))  # avoid resubmit on refresh

    return render_template(
        "chat.html", user=user, history=rag.history(session["thread_id"]),
        selected=session.get("company"), error=session.pop("error", None),
    )


@app.route("/new")
def new_conversation():
    if current_user():
        session["thread_id"] = rag.new_thread_id(session["email"])
    return redirect(url_for("chat"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
