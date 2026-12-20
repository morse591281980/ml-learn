# Instructor guide

## One-time setup

### 1. Repository and Colab
* The course lives in this GitHub repository. Every notebook has an **Open in Colab** badge.
* The repository must be **public** for students to open the Colab badges without a GitHub account. It contains only notebooks, slides and docs; the datasets are downloaded from the book's own data repository.
* Moving the course to another account or repository name? Run `python tools/set_github_owner.py NEW_OWNER` and update `REPO` in `tools/build_notebooks.py`, then rebuild.

### 2. Collaboration features (repository → Settings)
* **General → Features → Discussions** ✅. The course Q&A forum. Suggested categories: *Q&A*, *Announcements*, *Show your work*.
* **Actions** are on by default. `.github/workflows/test-notebooks.yml` runs every notebook on each push, so a broken notebook is caught before students open it.
* **Pages → Deploy from branch `main` / root** (once the repo is public). This puts the slide decks online at `https://morse591281980.github.io/ml-learn/slides/...`.

### 3. Check Colab
Open `README.md` on GitHub and click the Session 00 badge. The first cell should print **✅ Ready**.

### 4. Share with students
Send the repository link and ask students to do **Session 00** before Session 1.

## Day-to-day workflow
* **Notebooks** are generated: edit `tools/build_notebooks.py` (and `tools/session01.py` etc.), then run `python tools/build_notebooks.py` and commit.
* **Slides** are generated: edit the template in `tools/decks/`, then run `python tools/decks/build_decks.py`.
* Notebooks follow the code of the book's official notebooks ([ageron/handson-ml2](https://github.com/ageron/handson-ml2)) and use the same datasets.
* Notebooks are fully worked by design: every cell runs as is and nothing needs filling in.

## Optional: GitHub Classroom
To collect students' work, [GitHub Classroom](https://classroom.github.com) gives each student a private copy of the repository. For a 10-hour course, asking students to share a link to their Colab copy is usually enough.

## Teaching tips
* Run the interactive slide first, then name the concept. Seeing the picture before the theory works well for newcomers.
* Ask students to change one number in a cell and predict what will happen before they run it.
* Keep the last 10 minutes for questions about applying the session to their own work.
