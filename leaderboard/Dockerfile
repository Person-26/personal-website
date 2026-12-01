# The leaderboard's image: Node (built-in sqlite) and the game's shared code. Built from the repo's
# root (see fly.toml), so it can take public/antenna-*.js.
FROM node:24-slim
WORKDIR /app
COPY public/antenna-physics.js public/antenna-levels.js ./public/
COPY leaderboard/server.mjs ./leaderboard/
ENV NODE_ENV=production
CMD ["node", "leaderboard/server.mjs"]
