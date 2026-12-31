# The whole game in one image: the client is built first, then served by the Python server.
FROM node:22-slim AS client
WORKDIR /client
COPY client/package.json client/package-lock.json ./
RUN npm ci
COPY client/ ./
# Only for sign-in. Both are public: they end up in the page.
ARG VITE_SUPABASE_URL=""
ARG VITE_SUPABASE_ANON_KEY=""
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
# numba only reuses compiled code on the processor model it was compiled for, and an image runs on
# whatever the host has. So compile for any with AVX2, which every current x86 server has.
ARG CPU_NAME=haswell
ARG CPU_FEATURES=+avx,+avx2,+fma,+bmi,+bmi2,+popcnt
ENV NUMBA_CPU_NAME=$CPU_NAME NUMBA_CPU_FEATURES=$CPU_FEATURES PYTHONUNBUFFERED=1
COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt
COPY battleline/ battleline/
COPY server/ server/
RUN python -m battleline.ai.bot
COPY --from=client /client/dist client/dist
# One process, whatever the host suggests in WEB_CONCURRENCY: the tables are kept in its memory.
CMD ["sh", "-c", "exec uvicorn server.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
