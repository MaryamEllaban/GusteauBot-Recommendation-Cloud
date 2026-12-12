# GusteauBot — Hybrid Restaurant Recommendation System

A containerized hybrid restaurant recommendation web application developed as a university project.

## 1. Main Features

- User registration and authentication.
- Restaurant menu browsing.
- User ratings (1–5 stars).
- User preference management.
- Personalized top-N recommendations.
- Hybrid recommendation engine.
- PostgreSQL persistent storage.
- Docker Compose deployment.

## 2. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| Database | PostgreSQL 16 |
| Deployment | Docker, Docker Compose |
| Recommendation | Item-Based CF, Matrix Factorization, Knowledge-Based |

## 3. Recommendation Approaches

Five recommendation approaches are implemented:

1. Demographic Recommendation.
2. Knowledge-Based Recommendation.
3. Content-Based Recommendation using TF-IDF.
4. Item-Based Collaborative Filtering.
5. Matrix Factorization.

The active weighted hybrid model is H2:

- Item-Based Collaborative Filtering: 20%.
- Matrix Factorization: 20%.
- Knowledge-Based: 60%.

The Knowledge-Based component combines category matching (60%) and budget matching (40%).

Content-Based TF-IDF and demographic recommendation are exposed as separate recommendation approaches through the API. They are not components of the H2 weighted score.

## 4. Requirements

- Docker Engine or Docker Desktop.
- Docker Compose v2.
- Git.
- A modern web browser.

## 5. Environment Configuration

Clone the repository, then create a private environment file from the example:

```bash
cp .env.example .env
```

Edit `.env` and replace both placeholder values:

- `POSTGRES_PASSWORD`: use a strong, unique database password.
- `JWT_SECRET_KEY`: use a long, random secret key.

Do not commit or publish `.env`.

| Variable | Purpose |
|---|---|
| POSTGRES_DB | PostgreSQL database name |
| POSTGRES_USER | PostgreSQL username |
| POSTGRES_PASSWORD | PostgreSQL password |
| JWT_SECRET_KEY | JWT signing secret |
| JWT_ALGORITHM | JWT algorithm; default HS256 |
| ACCESS_TOKEN_EXPIRE_MINUTES | Token lifetime in minutes; default 30 |

## 6. Run Locally

From the project root:

```bash
docker compose up -d --build
docker compose ps
```

Open:

http://localhost:8081

Backend health endpoint:

http://localhost:8081/health

## 7. Production Deployment

The production configuration uses `docker-compose.prod.yml`.

Before starting, ensure that:

- `.env` exists and contains valid secrets.
- `backend/app/models/production_model.pkl` exists.
- Docker Engine and Docker Compose are available.

Start production services:

```bash
docker compose -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.prod.yml ps
```

The production frontend is exposed on port 80.

Open:

http://YOUR_SERVER_IP

Backend health endpoint:

http://YOUR_SERVER_IP/health

The PostgreSQL database is not published on a host port in the production configuration.

## 8. Stop the Application

For local deployment:

```bash
docker compose stop
```

For production deployment:

```bash
docker compose -f docker-compose.prod.yml stop
```

To start stopped production services again:

```bash
docker compose -f docker-compose.prod.yml up -d
```

The database uses a persistent Docker volume. Do not use `docker compose down -v` unless you intentionally want to delete the database volume and its data.

## 9. API

The backend API is served by FastAPI on port 8000 inside the Docker network. The frontend Nginx service proxies API requests.

The production Nginx configuration hides the interactive API documentation endpoints.

## 10. Datasets and Evaluation

- `datasets/`: menu catalog, rating data, and evaluation splits.
- `scripts/`: experiment, evaluation, and utility scripts.
- `reports/`: generated evaluation metrics, comparison tables, and figures.
- `deliverables/`: final project report files.

The menu catalog contains 134 menu items transcribed from the user-supplied `Jewel Menu.pdf`, identified as a Golden Jewel Ismailia Hotel & Resort menu. The supplied PDF contains 21 pages, with menu content on pages 3–21. No public source URL or publication date was established.

The user and rating interactions used for project evaluation are synthetic, not real customer feedback. The recorded production dataset inventory was 1,000 synthetic users and 22,491 ratings across 134 menu items (recorded on 2026-12-12).

Rating prediction is evaluated using MAE and RMSE. Top-N ranking is evaluated using Precision@3, Recall@3, and NDCG@3. These metric families measure different tasks and should not be directly compared.

## 11. Important Scope Notes and Limitations

- H2 combines Item-Based CF, Matrix Factorization, and Knowledge-Based scoring.
- Content-Based and demographic methods are available separately.
- Dietary preferences are stored, but verified structured ingredient/allergen metadata is not currently available to guarantee dietary filtering.
- Synthetic interactions are useful for reproducible development and evaluation but do not establish real-world customer satisfaction.

## 12. Security

- Never publish `.env`, credentials, private keys, real user data, or database backups containing personal information.
- Use unique, strong secrets for PostgreSQL and JWT.
- `.env` is excluded from Git through `.gitignore`.
- `.env.example` contains placeholders only.
- The production model artifact is mounted read-only in the production container.

## 13. Offline Deployment

The source package alone may require internet access to download base images and dependencies on first setup. For a fully offline deployment, use the separately exported Docker image archive and verify that all required application assets and dependencies are available locally before disconnecting from the internet.

## 14. Project Team

Developed as a university team project.
