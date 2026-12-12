/* Arm status of the station page: CAN link, gripper opening and joint angles. */
const $=id=>document.getElementById(id);
const ARM_PROBLEMS={no_feedback:'no fresh feedback',arm_silent:'arm silent on CAN',can_down:'CAN interface down',no_adapter:'no CAN adapter',checking:'checking…'};
function showArmLink(link){
 const ok=link.status==='connected',text='Arm · '+(ok?'connected':ARM_PROBLEMS[link.status]),level=ok?'ok':link.status==='checking'?'':'error';
 $('arm-link').textContent=text;$('arm-link').className='link-pill'+(level?' link-'+level:'');
 $('arm-link').title=link.message+(link.rx_fps?` · CAN ${Math.round(link.rx_fps)} frames/s`:'');
}
function showGripper(robot){
 const opening=robot?.fresh?robot.gripper_opening_m:null;
 $('gripper-opening').textContent=Number.isFinite(opening)?`Gripper · ${(opening*1000).toFixed(1)} mm`:'Gripper · no feedback';
 $('gripper-opening').className='link-pill'+(Number.isFinite(opening)?'':' link-error');
}
async function poll(){
 try{
  const response=await fetch('/state',{cache:'no-store'});if(!response.ok)throw Error('State service error');
  const state=await response.json(),robot=state.robot;
  showArmLink(state.robot_link);showGripper(robot);
  $('feedback').dataset.stream=robot?.fresh?robot.command.stream_id:'';
  $('feedback').textContent=robot?.fresh?(robot.simulation?'Simulated':'Real')+' · J1–J6 (°): '+robot.joint_positions_rad.map(v=>(v*180/Math.PI).toFixed(1)).join(' / '):'No fresh robot feedback.';
 }catch(error){$('feedback').dataset.stream='';$('arm-link').textContent='Station page disconnected';$('arm-link').className='link-pill link-error';}
 setTimeout(poll,500);
}
poll();
