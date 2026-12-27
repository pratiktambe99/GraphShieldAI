# GraphShield AI — dashboard image (React + Vite served by nginx).
#
# Build context is the REPO ROOT (so docker/nginx.conf is reachable):
#   docker build -f docker/frontend.Dockerfile .
#
# NOTE: this image has not been built here (Docker is not installed on the
# development machine); see README "Running with Docker" for requirements.

FROM node:22-alpine AS build

WORKDIR /app

COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci

COPY app/frontend/ ./

# Relative API base: nginx proxies /health, /transactions, /alerts, /models,
# /metrics to the backend container (see docker/nginx.conf).
ENV VITE_API_URL=""
RUN npm run build

FROM nginx:1.27-alpine AS runtime

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80