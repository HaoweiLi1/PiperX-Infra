/* Live pictures of the recorded views; a camera is named by its config/camera.yaml key. */
(()=>{
'use strict';
const FRAME_INTERVAL_MS=250;
// The previous picture stays this long without a fresh one, which bridges slow replies on a remote link.
const CAMERA_LOST_MS=3000;
for(const figure of document.querySelectorAll('#live-cameras figure')){
 const camera=figure.dataset.camera, picture=figure.querySelector('img'), status=figure.querySelector('[role=status]');
 let shownAt=null;
 const poll=async()=>{
  try{
   const response=await fetch(`/camera/${camera}/frame`,{cache:'no-store'});
   const packet=await response.json();if(!response.ok||!packet.ok)throw Error(packet.error);
   const image=new Image();image.src=packet.image;await image.decode();
   picture.src=image.src;picture.hidden=false;
   status.textContent=`Live · ${packet.width} × ${packet.height}`;
   shownAt=performance.now();
  }catch(error){
   if(shownAt===null||performance.now()-shownAt>=CAMERA_LOST_MS){
    shownAt=null;picture.removeAttribute('src');picture.hidden=true;status.textContent=`Unavailable · ${error.message}`;
   }
  }finally{setTimeout(poll,FRAME_INTERVAL_MS);}
 };
 poll();
}
})();
