import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { appName, gitConfig } from './shared';

export function BonnxMark({ className = 'size-5' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="6" className="fill-[#0a0a0a] dark:fill-[#171717]" />
      <rect x="6" y="6" width="8.5" height="8.5" rx="1.2" fill="#fafafa" />
      <rect x="17.5" y="6" width="8.5" height="8.5" rx="1.2" fill="#ea580c" className="dark:fill-[#fb923c]" />
      <rect x="6" y="17.5" width="8.5" height="8.5" rx="1.2" fill="#fafafa" opacity="0.45" />
      <rect x="17.5" y="17.5" width="8.5" height="8.5" rx="1.2" fill="#fafafa" />
    </svg>
  );
}

export function baseOptions(): BaseLayoutProps {
  return {
    nav: {
      title: (
        <span className="inline-flex items-center gap-2 font-mono font-semibold tracking-tight text-sm">
          <BonnxMark className="size-5" />
          <span>{appName}</span>
        </span>
      ),
    },
    links: [
      {
        text: 'Docs',
        url: '/docs',
        active: 'nested-url',
      },
      {
        text: 'API Reference',
        url: '/docs/api/v0',
        active: 'nested-url',
      },
      {
        text: 'Why bonnx',
        url: '/docs/why-bonnx',
        active: 'url',
      },
      {
        text: 'Playground',
        url: '/playground',
        active: 'url',
      },
      {
        text: 'Benchmarks',
        url: '/docs/benchmarks',
      },
    ],
    githubUrl: `https://github.com/${gitConfig.user}/${gitConfig.repo}`,
  };
}
