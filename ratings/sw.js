/* App shell for offline use. Pages: network first (4 s), then the saved copy. Versioned files and icons: saved copy first. Data is saved by the page itself. */
const V="shell-1";
self.addEventListener("install",e=>{e.waitUntil(caches.open(V).then(c=>c.add(new Request("./",{cache:"reload"}))).catch(()=>{}).then(()=>self.skipWaiting()))});
self.addEventListener("activate",e=>{e.waitUntil(caches.keys().then(K=>Promise.all(K.filter(k=>k.startsWith("shell-")&&k!==V).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener("fetch",e=>{const r=e.request;if(r.method!=="GET")return;const u=new URL(r.url);const scope=new URL(self.registration.scope);
  if(r.mode==="navigate"&&u.origin===scope.origin&&u.pathname===scope.pathname){e.respondWith((async()=>{const c=await caches.open(V);const old=await c.match(scope.href);const net=fetch(r).then(x=>{if(x&&x.ok)c.put(scope.href,x.clone());return x});
      if(!old)return net;const t=new Promise(res=>setTimeout(()=>res(old),4000));return Promise.race([net.catch(()=>old),t])})());return}
  const font=/fonts\.(googleapis|gstatic)\.com$/.test(u.hostname),own=u.origin===scope.origin&&u.pathname.startsWith(scope.pathname)&&(/\/app-[\w-]+\.(js|css)$/.test(u.pathname)||/\/(icon|mark)-[\w]+\.png$/.test(u.pathname)),logo=u.hostname==="a.espncdn.com"&&u.pathname==="/combiner/i"&&r.mode==="cors";
  if(font||own||logo){e.respondWith((async()=>{const c=await caches.open(V);const h=await c.match(r);if(h)return h;const x=await fetch(r);if(x&&x.ok&&x.type!=="opaque"){c.put(r,x.clone());if(own)c.keys().then(K=>{const m=/app-([a-z]+)-/.exec(u.pathname);if(m){const L=K.filter(k=>k.url.includes("/app-"+m[1]+"-"));L.slice(0,Math.max(0,L.length-2)).forEach(k=>c.delete(k))}})}return x})())}});
