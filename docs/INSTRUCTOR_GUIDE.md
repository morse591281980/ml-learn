# Instructor guide

## One-time setup (≈15 minutes)

### 1. Put the repository on GitHub
1. Create a GitHub account if you don't have one (free), signed up with **mehdi.ordikhani@gmail.com** or your university email.
2. Create a new **public** repository named `ml-learn`, empty: no README, no .gitignore.
   *It must be public for Colab badges and `pip install` to work for students without GitHub accounts. It contains no patient data.*
3. Point the course at your account and push:
   ```bash
   cd ml-learn
   python tools/set_github_owner.py YOUR_GITHUB_USERNAME   # rewrites every badge and install link
   git init && git add . && git commit -m "Course skeleton"
   git branch -M main
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/ml-learn.git
   git push -u origin main
   ```
   No command line? Use **GitHub Desktop** (desktop.github.com): *File → Add local repository*, then *Publish*. Run `set_github_owner.py` first, or ask Claude to do it.

### 2. Turn on the collaboration features (repository → Settings)
* **General → Features → Discussions** ✅. This is the course Q&A forum. Create categories: *Q&A*, *Announcements*, *Show your work*.
* **Actions** are on by default. The workflow in `.github/workflows/test-notebooks.yml` runs every notebook on each push, so you know a change didn't break anything.
* Optional: **Pages → Deploy from branch `main` / root**. This gives the README a public web address.

### 3. Check Colab
Open `README.md` on GitHub and click the Session 00 badge. It should open in Colab and the first cell should install `cardioml` and print **✅ Ready**.

### 4. Share with students
Send students the repository link and ask them to do **Session 00** before Session 1. The repository link is all they need.

## Optional: GitHub Classroom (to collect exercise submissions)
If you want to see each student's completed notebooks, use [GitHub Classroom](https://classroom.github.com) (free for teachers). It creates a private copy of this repository per student, and you can view all submissions in one dashboard. For a 10-hour course, the simpler alternative is to ask students to share their Colab copy link (Share → anyone with the link can view).

## Day-to-day workflow
* **Edit notebooks** in `tools/build_notebooks.py`, not in the `.ipynb` files. Then run `python tools/build_notebooks.py` and commit. This keeps every notebook consistent.
* **Add an auto-checked exercise:** register it in `cardioml/checks.py` (`_EXERCISES["s03_threshold"] = (validator, hint)`), then use `check("s03_threshold", answer)` in the notebook.
* **Release solutions** after each session by committing the matching file in `solutions/`. Or keep `solutions/` in a separate private repository until the course ends.
* Students always get the latest version: badges open the notebook from `main`, and the setup cell installs the latest `cardioml`.

## Teaching tips for clinician learners
* Start every concept with a clinical analogy (threshold ↔ troponin cut-off; overfitting ↔ memorising old exam questions; validation set ↔ a second hospital).
* Run the warm-up demo first, then explain. Seeing the picture before the theory works well for this audience.
* Pair a stronger coder with a beginner during exercises.
* Keep the last 10 minutes for "How would I use this in my PhD project?"
