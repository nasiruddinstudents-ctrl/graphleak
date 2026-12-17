# Publishing graphleak with a DOI (about 15 minutes)

1. Sign in to https://zenodo.org with your GitHub account (Log in -> GitHub).
2. In Zenodo: your name (top right) -> GitHub -> click "Sync now", then switch ON the repository `graphleak` once it exists (do step 3 first if it is not listed yet).
3. On GitHub, create a new public repository named `graphleak` (no README, no license: they are already in this folder).
4. In Terminal, from this folder:
       git init
       git add .
       git commit -m "graphleak 0.3.0"
       git branch -M main
       git remote add origin https://github.com/nasiruddinstudents-ctrl/graphleak.git
       git push -u origin main
5. On GitHub: Releases -> "Draft a new release" -> tag `v0.3.0` -> title `graphleak 0.3.0` -> paste the 0.3.0 section of CHANGELOG.md -> Publish.
6. Within a few minutes Zenodo creates the DOI. Copy the DOI badge from Zenodo into the top of README.md and push again.
