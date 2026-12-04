const CACHE='cxr-interface-v2';
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(['/','/manifest.webmanifest','/icon.svg','/icon-192.png','/icon-512.png'])).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
 const url=new URL(e.request.url);
 if(e.request.method!=='GET'||url.origin!==self.location.origin||url.pathname.startsWith('/api/')||e.request.headers.has('Authorization'))return;
 const modelAsset=url.pathname.startsWith('/models/tb-baseline/')||url.pathname.startsWith('/ort/');
 const interfaceAsset=url.pathname==='/'||url.pathname.startsWith('/assets/')||url.pathname.startsWith('/icon')||url.pathname==='/manifest.webmanifest'||url.pathname==='/style.css';
 if(!modelAsset&&!interfaceAsset&&e.request.mode!=='navigate')return;
 const fetchAndCache=()=>fetch(e.request).then(r=>{
  if(r.ok&&(modelAsset||interfaceAsset)){const copy=r.clone();e.waitUntil(caches.open(CACHE).then(c=>c.put(e.request,copy)).catch(()=>{}));}
  return r;
 });
 if(modelAsset&&!url.pathname.endsWith('manifest.json')){e.respondWith(caches.match(e.request).then(r=>r||fetchAndCache()));return;}
 e.respondWith(fetchAndCache().catch(()=>caches.match(e.request).then(r=>r||(e.request.mode==='navigate'?caches.match('/'):Response.error()))));
});
