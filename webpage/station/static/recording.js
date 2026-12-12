/* Episode recording: the button starts and saves one episode of the LeRobot dataset; the label is its task text. */
(()=>{
'use strict';
const $=id=>document.getElementById(id);
let recording=false,episodeStream;
let changing=false;
async function api(data){
 const response=await fetch('/recording',data===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const value=await response.json();if(!response.ok||!value.ok)throw Error(value.error||'Recording request failed');return value.recording;
}
function show(state){
 recording=state.state==='recording';
 episodeStream=state.stream_id;
 const finalizing=state.state==='finalizing';
 $('recording-toggle').disabled=changing||finalizing;
 $('recording-toggle').textContent=finalizing?'Saving…':recording?'Save episode':'Record episode';
 $('recording-status').textContent=`Recording · ${state.state}`+(recording?` · ${state.frames} frames of "${state.task}"`:'')+(state.path?` · ${state.path}`+(state.episodes===null?'':` (${state.episodes} episodes)`):'')+(state.error?` · ${state.error}`:'');
 $('recording-config').textContent=`${state.fps} Hz · ${Object.entries(state.views||{}).map(([view,camera])=>`${view} = ${camera}`).join(' · ')}`;
}
$('recording-toggle').onclick=async()=>{
 changing=true;
 $('recording-toggle').disabled=true;
 try{
  const stream_id=recording?episodeStream:$('feedback').dataset.stream;
  if(!stream_id)throw Error('No fresh robot feedback.');
  const state=await api(recording?{action:'stop',stream_id}:{action:'start',label:$('recording-label').value,stream_id});
  changing=false;
  show(state);
 }catch(error){
  changing=false;
  $('recording-toggle').disabled=false;
  $('recording-status').textContent=error.message;
 }
};
async function poll(){
 try{show(await api());}catch(error){$('recording-status').textContent=error.message;}
 finally{setTimeout(poll,1000);}
}
poll();
})();
