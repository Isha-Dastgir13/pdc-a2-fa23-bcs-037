# PDC Assignment 2 – Step-by-step guide (Isha, FA23-BCS-037)

All the code is already written. Your job is the account, cloud and clicking steps below. Do them **in order**.
Grey boxes are commands to copy and paste. Wherever you see `<...>`, put your own value there.

Names you must use (from your config):
- GitHub repo: **pdc-a2-fa23-bcs-037**
- Docker Hub repo: **fa23-bcs-037-food101**

Time needed: about 1 hour of your work + about 1 hour of waiting for the first Kaggle training.
Kaggle GPU quota is about 30 h/week. One first run plus 2–3 retrains uses well under 5 h.

---

## Step 0 – Accounts (15 min)

1. **Kaggle** (kaggle.com)
   - Settings → **Phone verification**. Without it you get no GPU and no internet in notebooks.
   - Settings → API → **Create Legacy API Key**. This downloads `kaggle.json` (it holds your username + key).
     Keep this file secret. If Kaggle only gives you a token and no kaggle.json, tell me and I'll adjust the scripts.
   - Open https://www.kaggle.com/datasets/dansbecker/food-101 once while logged in (accept any terms it shows).
2. **Docker Hub** (hub.docker.com)
   - Account Settings → Personal access tokens → **Generate new token**, access **Read & Write**. Copy the token.
3. **GitHub**: create a **public** repo named `pdc-a2-fa23-bcs-037` (empty, no README).
   - Settings → Collaborators → **Add people** → `qasimalik@gmail.com`.

## Step 1 – Put the code on GitHub (5 min)

Unzip `pdc-a2-fa23-bcs-037.zip`. On your laptop, inside that folder:
```bash
git init
git add .
git commit -m "PDC A2 initial code"
git branch -M main
git remote add origin https://github.com/<your-github-username>/pdc-a2-fa23-bcs-037.git
git push -u origin main
```
(Or GitHub web → "uploading an existing file" → drag all files and folders in.)

Open `kaggle/kernel-metadata.json` on GitHub and replace the 3× `YOUR_KAGGLE_USERNAME` with your Kaggle username,
then commit. The scripts also do this automatically, but the report should show the real file.

## Step 2 – EC2 VM (15 min)

AWS Console → EC2 → **Launch instance**
- Name `pdc-a2-jenkins` · AMI **Ubuntu Server 24.04 LTS** · Type **t3.medium** (4 GB, the minimum when Jenkins + app share a VM)
- Key pair: create one and download the `.pem`
- Storage: **30 GB** gp3
- Security group, inbound rules: **22** (SSH), **8080** (Jenkins), **8000** (the app), source `0.0.0.0/0`
- Launch. Then EC2 → **Elastic IPs** → Allocate → Associate with this instance, so the IP never changes.

> If you use an **AWS Academy Learner Lab**, the VM stops when the lab session ends, but the grader needs it
> running until grading is over. Use a normal AWS account if you can, or restart the lab and check the VM every day.

SSH in and run the setup script:
```bash
ssh -i <key>.pem ubuntu@<ELASTIC-IP>
git clone https://github.com/<your-github-username>/pdc-a2-fa23-bcs-037.git
cd pdc-a2-fa23-bcs-037
bash scripts/setup_vm.sh          # installs swap, Docker, Java, Jenkins, Kaggle CLI (~5 min)
```
At the end it prints the **Jenkins admin password**. Save it. Then `exit` and SSH in again.

## Step 3 – Kaggle CLI + private datasets (5 min)

From your **laptop**, copy kaggle.json to the VM:
```bash
scp -i <key>.pem kaggle.json ubuntu@<ELASTIC-IP>:~
```
On the VM:
```bash
mkdir -p ~/.kaggle && mv ~/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
kaggle datasets list -s food-101                     # should list dansbecker/food-101
kaggle kernels push --help | grep -A3 accelerator    # send me this output if it looks different
cd ~/pdc-a2-fa23-bcs-037
bash scripts/kaggle_create_datasets.sh               # creates fa23-bcs-037-batches + fa23-bcs-037-checkpoint (private)
```
Check on kaggle.com → Your Work → Datasets that both exist and show **Private**. A new dataset takes 1–2 minutes to process.

## Step 4 – First training run on Kaggle (Part-I, ~45–60 min of waiting)

```bash
bash scripts/start_first_training.sh
```
Open the link it prints (kaggle.com/code/<you>/fa23-bcs-037-food101-train) and look at the **Logs**:
- The first lines must say **`GPU count: 2 -> Tesla T4, Tesla T4`**.
  If it says 1 GPU or P100: open the notebook → Edit → Settings → Accelerator **GPU T4 x2** → **Save Version → Save & Run All**.
- You will see one line per epoch. Epoch 1 runs on 1 GPU, the rest on 2 GPUs, and a `SPEEDUP:` line appears at the end.
- Wait until it is **Complete**. Take screenshots of the log (GPU count, epoch lines, speedup, final accuracy).
- If it fails, copy the error from the log and send it to me.

## Step 5 – Docker image + running app (10 min)

On the VM:
```bash
cd ~/pdc-a2-fa23-bcs-037
docker login -u <dockerhub-username>               # password = the Docker Hub token from Step 0
bash scripts/first_deploy.sh <dockerhub-username>
```
This downloads model.pt + metrics.json, saves them as the first checkpoint, builds and pushes
`<you>/fa23-bcs-037-food101:latest` and `:build-0`, and starts the container on port 8000.

Test it from your laptop:
```bash
curl http://<ELASTIC-IP>:8000/accuracy
curl -F "image=@some_food_photo.jpg" http://<ELASTIC-IP>:8000/predict
```
On hub.docker.com, check that the repo is **Public** and has both tags.

Then commit the split files (they're needed for the test batch):
```bash
git add train.txt test.txt && git commit -m "my split" && git push
```
(On the VM, `git push` asks for your GitHub username + a **personal access token**, not your password.
Or upload the two files with GitHub web from your laptop instead: `scp` them down first.)
Note: this push will trigger Jenkins later. That's harmless, because a push with no batch file just stops.

## Step 6 – Jenkins (15 min)

Open `http://<ELASTIC-IP>:8080` → paste the admin password → **Install suggested plugins** → create your admin user.

**Manage Jenkins → System** → Jenkins URL = `http://<ELASTIC-IP>:8080/` → Save.

**Manage Jenkins → Credentials → System → Global credentials → Add Credentials**, two times:
| Kind | ID | Username | Password |
|---|---|---|---|
| Username with password | `kaggle-api` | your Kaggle username | the `key` from kaggle.json |
| Username with password | `dockerhub` | your Docker Hub username | your Docker Hub token |

**New Item** → name `pdc-a2-fa23-bcs-037` → **Freestyle project**:
- Source Code Management → **Git** → URL `https://github.com/<you>/pdc-a2-fa23-bcs-037.git`, branch `*/main`
- Build Triggers → tick **GitHub hook trigger for GITScm polling**
- Build Environment → tick **Use secret text(s) or file(s)** → Add → **Username and password (separated)**:
  - credential `kaggle-api`, Username Variable `KAGGLE_USERNAME`, Password Variable `KAGGLE_KEY`
  - Add again: credential `dockerhub`, Username Variable `DOCKERHUB_USER`, Password Variable `DOCKERHUB_TOKEN`
- Build Steps → **Execute shell**:
  ```
  bash jenkins/build.sh
  ```
- Save.

**Manage Jenkins → Security → Authorization** → **Logged-in users can do anything** + tick **Allow anonymous read access** → Save.
Check this by opening the job in a private/incognito window. You must see it without logging in.

## Step 7 – GitHub webhook (2 min)

GitHub repo → Settings → Webhooks → Add webhook
- Payload URL `http://<ELASTIC-IP>:8080/github-webhook/` · Content type `application/json` · "Just the push event" → Add.
- The webhook's Recent Deliveries should show a green tick.

## Step 8 – Test the whole loop yourself (~20 min)

On the VM (or your laptop, with train.txt present):
```bash
cd ~/pdc-a2-fa23-bcs-037 && git pull
python3 scripts/make_test_batch.py batch_test 1000
git add data/batch_test.csv && git commit -m "test batch" && git push
```
In Jenkins a build should start within seconds. Open **Console Output**. It uploads the batch, starts Kaggle,
polls (~10–15 min), downloads, and ends with **`model deployed`** or **`model rejected`**. Both outcomes are fine.
Then check `curl http://<ELASTIC-IP>:8000/accuracy`. If the result was deployed, `model_version` should be `build-N`
and `trained_on_batch` should be `batch_test`.
**Screenshot this console log**, because the report needs one complete build.

Do NOT name your test file `batch_01.csv`, because that's the grader's name.

## Step 9 – Report (PDF ≤ 6 pages, ≥ 8 screenshots, file name `FA23-BCS-037.pdf`)

Use exactly these headings:
1. **Architecture**: pipeline diagram (GitHub → webhook → Jenkins → Kaggle datasets/kernel T4x2 → gate → Docker Hub → EC2 container). I can draw it for you.
2. **Jenkins**: screenshots of SCM, Build Trigger, Build Environment (credentials) and Execute shell, plus the `jenkins/build.sh` code.
3. **Dockerfile**: the `Dockerfile` and `kernel-metadata.json`.
4. **Console log**: one complete build's console output.
5. **Speedup**: first training minutes vs. retrain minutes (from both Kaggle logs or `training_log.json`), and the 1-GPU vs 2-GPU epoch time (the `SPEEDUP:` line).

Screenshots to collect: Kaggle log with GPU count 2 · epoch lines + speedup · final accuracy · Kaggle private datasets ·
Docker Hub tags · `/accuracy` in the browser · `/predict` curl result · Jenkins SCM · trigger · credentials binding ·
Execute shell · console log · GitHub webhook green tick · Jenkins security page. That's more than 8.

## Step 10 – Submit

- Google form: https://forms.gle/n4GBNzmZHY3wXANq5 (app URL `http://<ELASTIC-IP>:8000`, Jenkins `http://<ELASTIC-IP>:8080`, repos)
- Report PDF on the CUI portal.
- **Keep the VM, Jenkins and the container running** until sir says grading is over.

## Marks checklist
- [ ] `/accuracy` returns the six fields, accuracy ≥ 0.70, student_id `FA23-BCS-037`
- [ ] `gpus` = 2, `train_minutes` between 30 and 90
- [ ] `/predict` works on test images (≥ 0.65 accuracy)
- [ ] Docker Hub image is public, with `latest` + a version tag
- [ ] A push to `data/` starts a Jenkins build, which ends with "model deployed" or "model rejected"
- [ ] Report with 5 headings + ≥ 8 screenshots
