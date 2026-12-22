FROM node:22-alpine

WORKDIR /app

COPY server.mjs ./server.mjs
COPY out ./out

ENV PORT=7860
EXPOSE 7860

CMD ["node", "server.mjs"]
