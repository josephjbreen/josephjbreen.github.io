// SVD image compression demo: landscape, rank-k approximation, and layer k.
// Everything runs in the browser; no build step or server needed.
{
const $ = s => document.querySelector(s);
const sub = x => `<sub>${x}</sub>`;
const fmt = x => Math.round(x).toLocaleString('en-US');

// ---------- image, SVD and drawing helpers ----------
function gray(d,len){const A=new Float64Array(len);for(let i=0;i<len;i++)A[i]=0.299*d[4*i]+0.587*d[4*i+1]+0.114*d[4*i+2];return A}

function fromCanvas(W,H,draw){const c=document.createElement('canvas');c.width=W;c.height=H;const x=c.getContext('2d');draw(x,W,H);return gray(x.getImageData(0,0,W,H).data,W*H)}

function poly(x,W,H,pts,fill){x.fillStyle=fill;x.beginPath();pts.forEach(([a,b],i)=>i?x.lineTo(a*W,b*H):x.moveTo(a*W,b*H));x.closePath();x.fill()}

function landscape(x,W,H){
  let g=x.createLinearGradient(0,0,0,H*.62);g.addColorStop(0,'#4a6fb5');g.addColorStop(1,'#f5dba8');x.fillStyle=g;x.fillRect(0,0,W,H);
  x.fillStyle='#fff8de';x.beginPath();x.arc(W*.7,H*.3,W*.065,0,7);x.fill();
  x.fillStyle='rgba(255,255,255,.8)';
  [[.2,.16,.09,.03],[.27,.13,.06,.03],[.48,.22,.08,.025],[.86,.12,.07,.025]].forEach(([a,b,c,d])=>{x.beginPath();x.ellipse(a*W,b*H,c*W,d*H,0,0,7);x.fill()});
  poly(x,W,H,[[0,.62],[0,.5],[.1,.42],[.2,.52],[.34,.33],[.48,.5],[.6,.4],[.76,.55],[.9,.43],[1,.48],[1,.62]],'#8790b6');
  g=x.createLinearGradient(0,H*.62,0,H);g.addColorStop(0,'#6d86b4');g.addColorStop(1,'#1e2c4a');x.fillStyle=g;x.fillRect(0,H*.62,W,H*.38);
  x.fillStyle='rgba(255,240,200,.55)';for(let i=0;i<7;i++){const w=W*(.09-i*.011);x.fillRect(W*.7-w/2,H*(.68+i*.035),w,H*.012)}
  poly(x,W,H,[[0,.68],[0,.56],[.12,.5],[.26,.63],[.4,.54],[.55,.66],[.62,.68]],'#3a465f');
  x.fillStyle='#1f2b20';x.fillRect(0,H*.93,W,H*.07);
  [[.05,.97,.34],[.12,1,.42],[.19,.96,.26],[.9,1,.36],[.96,.97,.24]].forEach(([a,b,h])=>poly(x,W,H,[[a-h*.18,b],[a,b-h],[a+h*.18,b]],'#16231b'));
}

function svd(A,m,n){
  const T=n>m,M=T?n:m,N=T?m:n,G=[],V=[];
  for(let j=0;j<N;j++){const c=new Float64Array(M);for(let i=0;i<M;i++)c[i]=T?A[j*n+i]:A[i*n+j];G.push(c);const e=new Float64Array(N);e[j]=1;V.push(e)}
  for(let sweep=0;sweep<40;sweep++){
    let rot=0;
    for(let p=0;p<N-1;p++){const gp=G[p],vp=V[p];
      for(let q=p+1;q<N;q++){const gq=G[q],vq=V[q];let a=0,b=0,g=0;
        for(let i=0;i<M;i++){const x=gp[i],y=gq[i];a+=x*x;b+=y*y;g+=x*y}
        if(Math.abs(g)<=1e-11*Math.sqrt(a*b)||g===0)continue;
        rot++;const z=(b-a)/(2*g),t=(z>=0?1:-1)/(Math.abs(z)+Math.sqrt(1+z*z)),c=1/Math.sqrt(1+t*t),s=c*t;
        for(let i=0;i<M;i++){const x=gp[i],y=gq[i];gp[i]=c*x-s*y;gq[i]=s*x+c*y}
        for(let i=0;i<N;i++){const x=vp[i],y=vq[i];vp[i]=c*x-s*y;vq[i]=s*x+c*y}}}
    if(!rot)break}
  const sig=G.map(c=>{let s=0;for(const v of c)s+=v*v;return Math.sqrt(s)});
  const ord=[...sig.keys()].sort((a,b)=>sig[b]-sig[a]);
  const s=Float64Array.from(ord.map(i=>sig[i]));
  const L=ord.map(i=>{const c=new Float64Array(M),d=sig[i];if(d>1e-12)for(let r=0;r<M;r++)c[r]=G[i][r]/d;return c});
  const R=ord.map(i=>V[i]);
  return T?{s,U:R,V:L}:{s,U:L,V:R}}

function drawGray(c,data,h,w,f){c.width=w;c.height=h;const x=c.getContext('2d'),im=x.createImageData(w,h),d=im.data;
  for(let i=0;i<w*h;i++){let v=f(data[i]);v=v<0?0:v>255?255:v;d[4*i]=d[4*i+1]=d[4*i+2]=v;d[4*i+3]=255}x.putImageData(im,0,0)}

// ---------- app ----------
const n = 256, m = 192;                       // image is m rows x n columns
const A = fromCanvas(n, m, landscape);        // grayscale pixel values 0..255
const S = svd(A, m, n);                       // A = sum_k s[k] * U[k] * V[k]^T
const r = S.s.length;
let k = 10;

drawGray($('#cA'), A, m, n, v => v);
$('#k').max = r;
$('#capA').textContent = `${n} × ${m} pixels: ${fmt(m * n)} numbers`;

function maxAbs(a){ let x = 0; for (const v of a) x = Math.max(x, Math.abs(v)); return x || 1; }

function render(){
  const sl = $('#k');
  sl.value = k;
  sl.style.setProperty('--p', ((k - 1) / (r - 1) * 100) + '%');
  $('#kout').textContent = `k = ${k}`;

  // Rank-k approximation: sum of the first k layers
  const Ak = new Float64Array(m * n);
  for (let t = 0; t < k; t++){
    const s = S.s[t], u = S.U[t], v = S.V[t];
    for (let i = 0; i < m; i++){
      const a = s * u[i], o = i * n;
      for (let j = 0; j < n; j++) Ak[o + j] += a * v[j];
    }
  }
  drawGray($('#cK'), Ak, m, n, v => v);
  $('#t2').innerHTML = `Rank-${k} approximation A${sub(k)}`;
  $('#s2').textContent = `stores k(m+n+1) = ${fmt(k * (m + n + 1))} numbers (${(100 * k * (m + n + 1) / (m * n)).toFixed(1)}% of the original)`;

  // Layer k alone: sigma_k u_k v_k^T, with u_k and v_k drawn on the edges
  const s = S.s[k - 1], u = S.U[k - 1], v = S.V[k - 1], L = new Float64Array(m * n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) L[i * n + j] = s * u[i] * v[j];
  const mL = maxAbs(L), mu = maxAbs(u), mv = maxAbs(v);
  drawGray($('#cL'), L, m, n, x => 128 + 127 * x / mL);
  drawGray($('#cu'), u, m, 1, x => 128 + 127 * x / mu);
  drawGray($('#cv'), v, 1, n, x => 128 + 127 * x / mv);
  $('#t3').innerHTML = `Layer ${k} alone: σ${sub(k)}u${sub(k)}v${sub(k)}<sup>T</sup>`;
  $('#s3').innerHTML = `σ${sub(k)} = ${fmt(s)}; u${sub(k)} down the left, v${sub(k)} across the top, grey = 0`;
}

const setK = x => { k = Math.min(Math.max(1, x), r); render(); };
$('#k').addEventListener('input', e => setK(+e.target.value));
$('#minus').addEventListener('click', () => setK(k - 1));
$('#plus').addEventListener('click', () => setK(k + 1));
render();
}
