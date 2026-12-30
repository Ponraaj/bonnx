import { createFileRoute } from '@tanstack/react-router';
import { generateOGImage } from 'fumadocs-ui/og/takumi';
import * as React from 'react';
import { source } from '@/lib/source';
import { appName } from '@/lib/shared';

function bonnxOgIcon() {
  return React.createElement(
    'svg',
    { width: 56, height: 56, viewBox: '0 0 32 32', xmlns: 'http://www.w3.org/2000/svg' },
    React.createElement('rect', { width: 32, height: 32, rx: 6, fill: '#0a0a0a' }),
    React.createElement('rect', { x: 6, y: 6, width: 8.5, height: 8.5, rx: 1.2, fill: '#fafafa' }),
    React.createElement('rect', { x: 17.5, y: 6, width: 8.5, height: 8.5, rx: 1.2, fill: '#fb923c' }),
    React.createElement('rect', { x: 6, y: 17.5, width: 8.5, height: 8.5, rx: 1.2, fill: '#fafafa', opacity: 0.45 }),
    React.createElement('rect', { x: 17.5, y: 17.5, width: 8.5, height: 8.5, rx: 1.2, fill: '#fafafa' }),
  );
}

export const Route = createFileRoute('/og/docs/$')({
  server: {
    handlers: {
      GET: ({ params }) => {
        const slugs = (params._splat?.split('/') ?? []).filter((v) => v.length > 0).slice(0, -1);
        const page = source.getPage(slugs);
        if (!page) return new Response(undefined, { status: 404 });

        return generateOGImage({
          title: page.data.title,
          description: page.data.description,
          site: `${appName}.ponraaj.com`,
          primaryColor: 'rgba(234, 88, 12, 0.45)',
          primaryTextColor: '#fb923c',
          icon: bonnxOgIcon(),
          format: 'webp',
        });
      },
    },
  },
});
