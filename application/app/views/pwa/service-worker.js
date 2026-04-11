// CardiacSeg AI Service Worker
// Minimal service worker for PWA support

const CACHE_NAME = 'cardiacseg-v1';

self.addEventListener('install', event => {
  self.skipWaiting();
});

self.addEventListener('activate', event => {
  event.waitUntil(clients.claim());
});
