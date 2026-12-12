FROM node:22-alpine

ENV NODE_ENV=development \
    NEXT_TELEMETRY_DISABLED=1

RUN addgroup --system --gid 1001 nodejs && \
    adduser --system --uid 1001 nextjs

WORKDIR /app

COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci && \
    rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack

COPY apps/web ./
RUN chown -R nextjs:nodejs /app

USER nextjs

EXPOSE 3000

CMD ["./node_modules/.bin/next", "dev"]
