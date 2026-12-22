"use strict";
const $ = id => document.getElementById(id);
const clone = x => JSON.parse(JSON.stringify(x));
const esc = x => String(x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const words = {
  zh: {dedupe:'去重',dedupeManage:'去重管理',repeatPrevious:'与上一张重复',repeatPreviousHelp:'与上一编号图片重复，跳过当前图',repeatDone:'已排除重复图',restoreDuplicate:'撤销去重',restoreDone:'已恢复本图',restoreHelp:'把本图放回队列；原片与标注从未改动',exportUsable:'导出已确认可用记录（去重）',hideDuplicates:'隐藏重复图',scanDuplicates:'重新扫描全部图片',dedupeHelp:'仅折叠队列；原片、标注、修订和完整导出均保留。相似分组不等于已确认连拍。',keepImage:'保留本图，不再自动隐藏',hideImage:'标记本图重复',representative:'代表图编号',viewImage:'查看',dedupeScanning:'正在扫描，请稍候…',dedupeStale:'图片集已变化，请重新扫描；旧结果暂不隐藏图片。',duplicates:'重复',allRecords:'全部记录',logout:'退出登录',imagesPanel:'图片',editPanel:'标注',detailsPanel:'框与记录',panTool:'移动画面',mobileHint:'单指调框，双指缩放和平移；点眼时按住拖动，松手落点。',emptyConfirm:'检查整图后确认没有可辨鸟？现有框将被清除。',cancel:'返回',confirmAbsent:'确认全图无鸟',brand:'Z8 人工复核',actor:'复核者',export:'导出记录',help:'帮助',search:'搜索编号，例如 0024',all:'全部',todo:'未确认',correct:'原厂正确',partial_error:'原厂部分有误',error:'原厂有误',uncertain:'待确认',zero:'原厂无框',more:'显示更多',previous:'← 上一张',next:'下一张 →',select:'V 选择 / 调框',drawBird:'B 鸟框',drawHead:'H 头框',drawEye:'E 眼点',drawEyeBox:'R 眼框',drawUncertain:'U 疑似框',delete:'删除选中',clearAll:'清空所有框',undo:'撤销',redo:'重做',showZ8:'显示 Z8 / 纠正框',showBaseline:'叠加原厂基线',continuous:'连续标注 B → H → E',fit:'适应全图',loading:'正在载入图片…',hint:'空白处拖框多选（完整包住）；Shift+拖框追加；Delete 删除，Ctrl+Z 撤销。',noBird:'确认无鸟',uncertainNext:'不确定并下一张',confirm:'确认并下一张 →',changes:'本图记录',presence:'画面内容',unassessed:'未判断',present:'有鸟',absent:'无鸟',presenceUncertain:'疑似 / 不确定',shapesTitle:'框与眼点',notes:'备注',notesPlaceholder:'漏了哪只鸟、哪个部位被遮挡…',restore:'恢复 Z8 原框',history:'修订历史',auxHelp:'p0/p1 是本图候选编号，不是鸟的身份；slot 是类别槽。slot 5 为辅助区域，不自动当整鸟标签。',bird:'鸟',head:'头',eye:'眼',eye_box:'眼框',auxiliary:'辅助区域',pending:'未查看',draft:'草稿',confirmed:'已确认',needs_adjudication:'待确认',saved:'已保存',saving:'保存中…',unsaved:'有未保存修改',conflict:'修订冲突，请先备份本机草稿再载入最新版本。',reload:'备份草稿并载入最新',localRecovery:'发现本机未保存的复核草稿。',recover:'恢复草稿',download:'下载草稿',ignore:'忽略本机草稿',checked:'已确认',part:'部位',rawCount:'原厂框',changesCount:'改动',added:'新增',removed:'删除',modified:'修改',retained:'保留',noCandidates:'原厂没有候选框：若有鸟请补画；若确实无鸟，请点“确认无鸟”。',willAccept:'未修改；点击确认后记为「原厂正确」。',willPartial:'保留部分原框；点击确认后记为「原厂部分有误」。',willError:'原框已全部纠正，或补上漏检；点击确认后记为「原厂有误」。',notConfirmed:'翻页和自动保存均不等于复核通过。',mustPresence:'请判断有鸟、无鸟或不确定；无鸟需明确确认。',mustAbsent:'空结果请点“确认无鸟”；若有漏检，请补画。',chooseUncertain:'存在疑似框或判断不确定，请点“不确定并下一张”。',finished:'当前筛选内已无未确认图片。',choose:'先选中一个框或眼点。',restored:'已恢复本图 Z8 基线，尚未确认。',saveFailed:'保存失败：',loadFailed:'图片载入失败，不能确认。',exportConfirmed:'导出已确认记录',exportAll:'导出所有已存记录（含草稿）',exportUncertain:'导出待确认记录',backup:'创建数据库快照',oldTool:'历史精标工具 / LLM 修订',helpText:'默认从冻结的 Z8 框开始。未改动的图也要点击确认才算正确；改动会逐框保存旧值、新值和部位。B/H 画鸟与头，E 点眼中心，R 画确实可辨的眼框，U 标疑似区域。V 模式下从空白处拖框，完整包住框或眼点即可多选；Shift+拖框可追加或从框内起拖。连续标注默认开启：进入无框图片时从 B 开始，新画鸟框后切 H、头框后切 E、眼点后切 V；看不清可按 V 跳过，下一只按 B。关闭后每次绘制都回到 V。“清空所有框”一次清除本图全部框和眼点，不确认无鸟、不翻页；Ctrl+Z 可整批恢复。Delete 批量删除，Ctrl+Z 整批撤销，Esc 取消选择，Enter 确认；方向键只翻页。原厂六槽与人工类别分开记录，辅助框不会自动变成整鸟真值。',historyEmpty:'本轮还没有保存记录。',backupDone:'快照已创建：',selected:'选中',inputOnly:'坐标与可见性仅描述 384×256 输入',imageReady:'原厂基线已载入；未作确认',reference:'查看原图参考',referenceHelp:'原图只作参考，框和可见性仍以输入为准。',referenceRead:'已查看原图参考',noReference:'本图没有可用的原图参考。',referenceFailed:'原图参考加载失败，请关闭后重试。',noResults:'没有符合筛选条件的图片。'},
  en: {dedupe:'Deduplicate',dedupeManage:'Manage duplicates',repeatPrevious:'Same as previous',repeatPreviousHelp:'Exclude this image as a duplicate of the previous numbered image',repeatDone:'Duplicate excluded',restoreDuplicate:'Undo deduplication',restoreDone:'Image restored',restoreHelp:'Return this image to the queue; originals and labels were never touched',exportUsable:'Export confirmed usable records (deduplicated)',hideDuplicates:'Hide duplicates',scanDuplicates:'Rescan all images',dedupeHelp:'Queue view only. Originals, labels, revisions and full exports are preserved. Similarity groups are not confirmed capture sequences.',keepImage:'Keep this image visible',hideImage:'Mark this image as duplicate',representative:'Representative image ID',viewImage:'View',dedupeScanning:'Scanning images…',dedupeStale:'Dataset changed. Rescan to enable hiding; stale results are not applied.',duplicates:'Duplicates',allRecords:'All records',logout:'Sign out',imagesPanel:'Images',editPanel:'Annotate',detailsPanel:'Shapes & notes',panTool:'Pan image',mobileHint:'One finger edits; two fingers zoom/pan. Hold and drag to place an eye precisely on release.',emptyConfirm:'Have you checked the entire image and found no identifiable bird? Existing shapes will be removed.',cancel:'Back',confirmAbsent:'Confirm no bird',brand:'Z8 human review',actor:'Reviewer',export:'Export',help:'Help',search:'Search ID, e.g. 0024',all:'All',todo:'Unconfirmed',correct:'Z8 correct',partial_error:'Z8 partly wrong',error:'Z8 wrong',uncertain:'Needs review',zero:'No Z8 boxes',more:'Show more',previous:'← Previous',next:'Next →',select:'V Select / edit',drawBird:'B Bird box',drawHead:'H Head box',drawEye:'E Eye point',drawEyeBox:'R Eye box',drawUncertain:'U Uncertain box',delete:'Delete selected',clearAll:'Clear all shapes',undo:'Undo',redo:'Redo',showZ8:'Show Z8 / corrected shapes',showBaseline:'Overlay original baseline',continuous:'Continuous B → H → E',fit:'Fit image',loading:'Loading image…',hint:'Drag empty space to fully enclose shapes; Shift+drag adds to selection. Delete removes; Ctrl+Z undoes.',noBird:'Confirm no bird',uncertainNext:'Uncertain & next',confirm:'Confirm & next →',changes:'This image',presence:'Image content',unassessed:'Unassessed',present:'Bird present',absent:'No bird',presenceUncertain:'Uncertain',shapesTitle:'Boxes and eye points',notes:'Notes',notesPlaceholder:'Missed bird, occluded part…',restore:'Restore Z8 baseline',history:'Revision history',auxHelp:'p0/p1 identify proposals in this image, not birds or tracks. A slot is a native class. Slot 5 remains auxiliary, not automatic bird ground truth.',bird:'Bird',head:'Head',eye:'Eye',eye_box:'Eye box',auxiliary:'Auxiliary',pending:'Unseen',draft:'Draft',confirmed:'Confirmed',needs_adjudication:'Needs review',saved:'Saved',saving:'Saving…',unsaved:'Unsaved changes',conflict:'Revision conflict. Back up this draft and load the current record.',reload:'Back up draft & reload',localRecovery:'An unsaved local review draft was found.',recover:'Recover',download:'Download draft',ignore:'Ignore local draft',checked:'Confirmed',part:'Part',rawCount:'Z8 boxes',changesCount:'Changes',added:'Added',removed:'Removed',modified:'Modified',retained:'Retained',noCandidates:'No Z8 proposals: add missed birds, or explicitly confirm no bird.',willAccept:'Unchanged; confirmation records “Z8 correct”.',willPartial:'Some original shapes retained; confirmation records “Z8 partly wrong”.',willError:'All original shapes corrected, or missed targets added; confirmation records “Z8 wrong”.',notConfirmed:'Navigation and autosave do not confirm correctness.',mustPresence:'Assess bird presence. No-bird results need explicit confirmation.',mustAbsent:'Empty results require “Confirm no bird”; add any missed targets.',chooseUncertain:'Resolve uncertain shapes or choose “Uncertain & next”.',finished:'No unconfirmed images remain in this filter.',choose:'Select a box or point first.',restored:'Z8 baseline restored, not confirmed.',saveFailed:'Save failed: ',loadFailed:'Image failed to load; confirmation is disabled.',exportConfirmed:'Export confirmed records',exportAll:'Export all saved records (including drafts)',exportUncertain:'Export uncertain records',backup:'Create database snapshot',oldTool:'Historical manual editor / LLM revisions',helpText:'Start from frozen Z8 proposals. Unchanged images count as correct only after confirmation. Each edit preserves before/after geometry and part. B/H draw bird/head, E adds an eye center, R draws a genuinely visible eye boundary, U adds uncertainty. In V mode, drag empty space to fully enclose boxes or points; Shift+drag adds to selection or starts inside a shape. Continuous annotation defaults on: empty images start with B; a new bird box advances to H, a head box to E, and an eye point to V. Press V to skip an unclear part, or B for another bird. When disabled, each drawing returns to V. Clear all shapes removes this image’s boxes and points without confirming absence or navigating; Ctrl+Z restores them together. Delete removes the selection, Ctrl+Z restores the batch, Esc clears selection, Enter confirms; arrows only navigate. Native slots and manual kinds remain distinct; auxiliary proposals are not automatic bird ground truth.',historyEmpty:'No saved records in this review workflow.',backupDone:'Snapshot created: ',selected:'Selected',inputOnly:'Coordinates and visibility describe only the 384×256 input',imageReady:'Z8 baseline loaded; not confirmed',reference:'View original reference',referenceHelp:'Reference only; geometry and visibility still describe input pixels.',referenceRead:'Original reference consulted',noReference:'No original reference is available for this image.',referenceFailed:'Reference failed to load. Close this dialog and try again.',noResults:'No images match this filter.'}
};
const S = {lang:localStorage.getItem('fba-z8-language')||'zh',rows:[],dedupe:null,hideDuplicates:localStorage.getItem('fba-z8-hide-duplicates')!=='false',filtered:[],limit:70,id:null,r:null,doc:null,rev:0,selected:new Set(),tool:'select',continuous:localStorage.getItem('fba-z8-continuous')!=='false',dirty:false,blocked:false,serial:0,saving:null,timer:null,undo:[],redo:[],gesture:null,space:false,view:{x:0,y:0,w:384,h:256},ready:false,transition:false,workspace:'',remote:false,pointers:new Map(),pinch:null,loupeImage:null};
const t=k=>(simple?simpleWords[S.lang]?.[k]:undefined)||words[S.lang][k]||words.en[k]||k;
const simpleWords={
  zh:{brand:'Z8 简洁标注',select:'V 选择 / 拖动',drawBird:'B 鸟身',drawHead:'H 鸟头',drawEye:'E 眼点',
      clearAll:'清空本图',showZ8:'显示标注',confirm:'确认并下一张 ⏎',uncertainNext:'不确定，待回看',
      hint:'拖动眼点可修正，E 添加眼点，Delete 删除，Enter 确认，← → 翻图。'},
  en:{brand:'Z8 quick editor',select:'V Select / drag',drawBird:'B Body',drawHead:'H Head',drawEye:'E Eye point',
      clearAll:'Clear image',showZ8:'Show annotations',confirm:'Confirm & next ⏎',uncertainNext:'Unsure / review later',
      hint:'Drag to correct an eye point; E adds, Delete removes, Enter confirms, ← → navigates.'},
};
const params=new URLSearchParams(location.search);
const simple=params.get('mode')==='simple';
const standbyView=simple&&params.get('set')==='standby';
const qaView=simple&&params.get('set')==='qa';
let qaReviews={};
const qaDone=row=>row&&row.status==='confirmed'&&row.revision>qaReviews[row.image_id]?.revision;
const qaDeferred=row=>row&&row.status==='needs_adjudication'&&row.revision>qaReviews[row.image_id]?.revision;
const needsReview=row=>qaView?Boolean(row&&!qaDone(row)&&!qaDeferred(row)):['pending','draft'].includes(row?.status);
const queueParam=simple?null:params.get('ids');
const drawInMode=item=>!simple||item.kind!=='auxiliary';
const eyeCenter=item=>item.point_xy||[
  (item.box_xyxy[0]+item.box_xyxy[2])/2,(item.box_xyxy[1]+item.box_xyxy[3])/2
];
const queueIds=queueParam===null?null:new Set(queueParam.split(',').filter(id=>/^fb_\d{4,}$/.test(id)));
const inQueue=row=>!queueIds||queueIds.has(row.image_id);
const slotColors=['#ff7970','#77dba5','#70bfff','#ffd974','#cda4fa','#edf1f5'];
const colors={bird:'#ff7970',head:'#77dba5',eye:'#70bfff',uncertain:'#dca5fb',auxiliary:'#edf1f5'};
const who=()=>({id:$('actor').value.trim()||'reviewer-local',kind:'human'});
let toastTimer;
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,4500);}
async function api(path,method='GET',value){const r=await fetch(path,{method,headers:value?{'Content-Type':'application/json'}:undefined,body:value?JSON.stringify(value):undefined});let data;try{data=await r.json()}catch{throw Error(`HTTP ${r.status}`)}if(!r.ok){const e=Error(data.error||`HTTP ${r.status}`);e.status=r.status;throw e}return data;}
function download(value,name){const blob=new Blob([JSON.stringify(value,null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
function recoveryKey(){return `fba-z8-draft-${S.workspace}-${S.id}`;}
function cache(){if(S.doc)try{localStorage.setItem(recoveryKey(),JSON.stringify({image_id:S.id,revision:S.rev,review:S.doc}));}catch{toast(t('unsaved'));}}
function translate(){document.documentElement.lang=S.lang==='zh'?'zh-CN':'en';document.querySelectorAll('[data-t]').forEach(e=>e.textContent=t(e.dataset.t));document.querySelectorAll('[data-ph]').forEach(e=>e.placeholder=t(e.dataset.ph));$('language').value=S.lang;$('continuous').checked=S.continuous;renderQueue();if(S.doc)render();}
function panel(name){document.body.dataset.panel=name;document.querySelectorAll('#mobileNav [data-panel]').forEach(b=>b.classList.toggle('active',b.dataset.panel===name));}
function notice(message,buttons=[]){const el=$('notice');el.replaceChildren();const span=document.createElement('span');span.textContent=message;el.append(span);for(const [label,fn] of buttons){const b=document.createElement('button');b.textContent=label;b.onclick=fn;el.append(b)}el.hidden=false;}
function clearNotice(){$('notice').hidden=true;$('notice').replaceChildren();}
function fail(e){if(e.status===409){S.blocked=true;cache();notice(t('conflict'),[[t('download'),()=>download({image_id:S.id,revision:S.rev,review:S.doc},S.id+'-draft.json')],[t('reload'),async()=>{download({image_id:S.id,revision:S.rev,review:S.doc},S.id+'-draft.json');localStorage.removeItem(recoveryKey());S.dirty=false;S.blocked=false;await load(S.id,true)}]]);}else toast(t('saveFailed')+e.message);$('saveState').textContent=S.blocked?t('conflict'):t('unsaved');}
function changed(){const baseline=new Map(S.r.baseline.items.map(x=>[x.id,x])),items=new Map(S.doc.items.map(x=>[x.id,x]));let added=0,removed=0,modified=0,retained=0;const parts=new Set();for(const [id,b] of baseline){const item=items.get(id);if(!item){removed++;parts.add(b.kind)}else if(JSON.stringify(item)===JSON.stringify(b))retained++;else{modified++;parts.add(b.kind);parts.add(item.kind)}}for(const [id,item] of items)if(!baseline.has(id)){added++;parts.add(item.kind)}return {added,removed,modified,retained,parts:[...parts],total:added+removed+modified};}
function filterRows(){const query=$('search').value.trim().toLowerCase(),filter=$('filter').value;S.filtered=S.rows.filter(r=>inQueue(r)&&(!S.hideDuplicates||!S.dedupe?.hidden?.[r.image_id]||!!query||filter==='duplicates')&&(!query||r.image_id.toLowerCase().includes(query))&&(filter==='all'||filter==='duplicates'&&!!S.dedupe?.hidden?.[r.image_id]||filter==='todo'&&['pending','draft'].includes(r.status)||filter==='zero'&&r.candidate_count===0||filter==='needs_adjudication'&&r.status===filter||r.decision===filter));}
function renderQueue(){filterRows();const scope=S.rows.filter(r=>inQueue(r)&&(!S.hideDuplicates||!S.dedupe?.hidden?.[r.image_id])),done=scope.filter(r=>qaView?qaDone(r):r.status==='confirmed').length,uncertain=scope.filter(r=>r.status==='needs_adjudication').length;$('progress').textContent=(queueIds?(S.lang==='zh'?'待修列表 · ':'Selected images · '):'')+`${qaView?(S.lang==='zh'?'已复核':'Rechecked'):t('checked')} ${done} / ${scope.length} · ${t('uncertain')} ${uncertain}`;$('queueCount').textContent=`${Math.min(S.limit,S.filtered.length)} / ${S.filtered.length}`;if(S.dedupe?.available)$('queueCount').textContent+=` · ${t('duplicates')} ${Object.keys(S.dedupe.hidden).length}`;$('queue').replaceChildren();for(const row of S.filtered.slice(0,S.limit)){const b=document.createElement('button');b.classList.toggle('active',row.image_id===S.id);const label=document.createElement('span');label.textContent=row.image_id;const small=document.createElement('small');small.textContent=t(row.decision==='unassessed'?row.status:row.decision)+(S.dedupe?.hidden?.[row.image_id]?' · '+t('duplicates'):'');
  if(qaView)small.textContent=qaDone(row)?(S.lang==='zh'?'已复核':'Rechecked'):
    qaDeferred(row)?t('uncertain'):qaReviews[row.image_id].kind==='fix'?(S.lang==='zh'?'建议改':'Fix'):(S.lang==='zh'?'建议看':'Check');
  b.append(label,small);b.onclick=()=>load(row.image_id).then(()=>panel('work')).catch(fail);$('queue').append(b)}if(!S.filtered.length){const empty=document.createElement('p');empty.className='muted';empty.textContent=t('noResults');$('queue').append(empty)}$('more').hidden=S.limit>=S.filtered.length;}
function select(ids=[]){S.selected=new Set(ids);}
function chosen(){return S.selected.size===1?S.doc?.items.find(x=>S.selected.has(x.id)):undefined;}
function marqueeItems(a,b){
  const left=Math.min(a.x,b.x),right=Math.max(a.x,b.x),top=Math.min(a.y,b.y),bottom=Math.max(a.y,b.y);
  return S.doc.items.filter(drawInMode).filter(item=>{
    if(simple&&item.kind==='eye'){
      const [x,y]=eyeCenter(item);return left<=x&&x<=right&&top<=y&&y<=bottom;
    }
    const box=item.box_xyxy;
    if(box)return left<=box[0]&&top<=box[1]&&box[2]<=right&&box[3]<=bottom;
    const [x,y]=item.point_xy;return left<=x&&x<=right&&top<=y&&y<=bottom;
  }).map(item=>item.id);
}
function previewMarquee(g,p){
  $('preview').replaceChildren();
  svg('rect',{x:Math.min(g.p.x,p.x),y:Math.min(g.p.y,p.y),width:Math.abs(p.x-g.p.x),height:Math.abs(p.y-g.p.y),
    fill:'#8fd5c5', 'fill-opacity':.12,stroke:'#b8ffeb','stroke-width':.8,'stroke-dasharray':'3 2','pointer-events':'none'},$('preview'));
  select([...g.selected,...marqueeItems(g.p,p)]);render();
}
function color(item){if(item.id.startsWith('p')){const p=S.r.baseline.predictions[Number(item.id.slice(1))],b=S.r.baseline.items.find(x=>x.id===item.id);if(p&&b?.kind===item.kind)return slotColors[p.class_slot]||colors[item.kind];}return colors[item.kind]||'#ddd';}
function svg(tag,attrs,parent,text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs||{}))e.setAttribute(k,String(v));if(text!==undefined)e.textContent=text;parent.append(e);return e;}
function drawItem(item,parent,original=false){const c=original?'#a3adba':color(item),selected=!original&&S.selected.has(item.id),width=selected?1.1:.65,g=svg('g',{'data-id':original?'':item.id,class:original?'':'shape','data-selected':selected},parent);if(original)g.setAttribute('pointer-events','none');if(simple&&item.kind==='eye'){
  const [x,y]=eyeCenter(item);
  svg('circle',{cx:x,cy:y,r:4.7,fill:'transparent','pointer-events':'all'},g);
  svg('circle',{cx:x,cy:y,r:2.3,fill:'none',stroke:'#111820','stroke-width':width+0.65,'pointer-events':'none'},g);
  svg('circle',{cx:x,cy:y,r:2.3,fill:'none',stroke:c,'stroke-width':width,'pointer-events':'none'},g);
  return g;
}if(item.box_xyxy){const [x1,y1,x2,y2]=item.box_xyxy;svg('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,fill:'transparent',stroke:c,'stroke-width':width,'stroke-dasharray':original?'2 2':''},g);if(selected&&S.selected.size===1)for(const [i,[x,y]] of [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].entries())svg('rect',{x:x-1.2,y:y-1.2,width:2.4,height:2.4,fill:'#17232e',stroke:c,'stroke-width':.55,'data-handle':i,'data-id':item.id,class:'handle'},g);}else{const [x,y]=item.point_xy;svg('circle',{cx:x,cy:y,r:2.6,fill:'transparent',stroke:c,'stroke-width':width},g);svg('path',{d:`M${x-4} ${y}h2 M${x+2} ${y}h2 M${x} ${y-4}v2 M${x} ${y+2}v2`,stroke:c,'stroke-width':.6},g);}return g;}
function renderCanvas(){$('baseline').replaceChildren();$('shapes').replaceChildren();if(!S.doc)return;if($('showBaseline').checked)for(const x of S.r.baseline.items)drawItem(x,$('baseline'),true);if($('showZ8').checked)for(const x of simple?[...S.doc.items.filter(x=>x.kind==='bird'||x.kind==='head'),
    ...S.doc.items.filter(x=>x.kind!=='bird'&&x.kind!=='head').filter(drawInMode)]:S.doc.items)drawItem(x,$('shapes'));$('canvas').setAttribute('viewBox',`${S.view.x} ${S.view.y} ${S.view.w} ${S.view.h}`);$('zoomText').textContent=`${Math.round(384/S.view.w*100)}%`;$('canvas').style.cursor=(S.space||S.tool==='pan')?'grab':S.tool==='select'?'default':'crosshair';}
function render(){if(!S.doc)return;if(!S.saving)$('saveState').textContent=S.blocked?t('conflict'):S.dirty?t('unsaved'):S.rev?t('saved'):t('imageReady');const d=changed();$('imageTitle').textContent=S.id;$('hint').textContent=!simple&&matchMedia('(pointer:coarse)').matches?t('mobileHint'):t('hint');
  if(simple)$('moreTools').href='/#'+S.id;
  if(qaView){
    const item=qaReviews[S.id],note=$('qaNote');
    note.hidden=!item;
    if(item)note.textContent=(item.kind==='fix'?'建议修改：':'建议回看：')+item.note;
  }$('imageMeta').textContent=`384 × 256 · ${t('rawCount')} ${S.r.baseline.items.length} · r${S.rev}`+(S.dedupe?.hidden?.[S.id]?` · ${t('duplicates')} → ${S.dedupe.hidden[S.id]}`:'');$('summary').innerHTML=`<span class="pill">${esc(t(S.doc.status))}</span><span class="pill">${esc(t('added'))} ${d.added}</span><span class="pill">${esc(t('modified'))} ${d.modified}</span><span class="pill">${esc(t('removed'))} ${d.removed}</span><p class="muted small">${esc(t('notConfirmed'))}</p>`;$('decisionPreview').textContent=!S.r.baseline.items.length&&!S.doc.items.length&&S.doc.presence!=='absent'?t('noCandidates'):d.total?(d.retained?t('willPartial'):t('willError')):t('willAccept');$('presence').value=S.doc.presence|| (S.doc.items.some(x=>['bird','head','eye'].includes(x.kind))?'present':'');if(document.activeElement!==$('notes'))$('notes').value=S.doc.notes;$('items').replaceChildren();for(const x of S.doc.items){const b=document.createElement('button');b.classList.toggle('active',S.selected.has(x.id));b.setAttribute('aria-pressed',String(S.selected.has(x.id)));const baseline=x.id.startsWith('p')?S.r.baseline.predictions[Number(x.id.slice(1))]:null;b.textContent=`${x.id} · ${t(x.kind)}${baseline?' · slot '+baseline.class_slot:' +'}`;b.style.borderLeft='3px solid '+color(x);b.onclick=()=>{select([x.id]);render()};$('items').append(b)}const item=chosen();if(!$('geometry').contains(document.activeElement)){$('geometry').replaceChildren();if(S.selected.size>1){const title=document.createElement('div');title.textContent=`${t('selected')}: ${S.selected.size}`;$('geometry').append(title)}if(item){const title=document.createElement('div');title.textContent=`${t('selected')}: ${item.id}`;$('geometry').append(title);const kinds=document.createElement('select');kinds.className='geometry-kind';for(const k of ['bird','head','eye','auxiliary','uncertain']){const o=document.createElement('option');o.value=k;o.textContent=t(k);o.selected=k===item.kind;kinds.append(o)}kinds.onchange=()=>{if(item.point_xy&&!['eye','uncertain'].includes(kinds.value)){render();return}edit(()=>S.doc.items.find(x=>x.id===item.id).kind=kinds.value)};$('geometry').append(kinds);const grid=document.createElement('div');grid.className='geometry-grid';const values=item.box_xyxy||item.point_xy,labels=item.box_xyxy?['x1','y1','x2','y2']:['x','y'];values.forEach((v,i)=>{const l=document.createElement('label');l.textContent=labels[i];const input=document.createElement('input');input.type='number';input.step='any';input.value=v;input.oninput=input.onchange=()=>{const current=S.doc.items.find(x=>x.id===item.id);if(!current)return;const next=(current.box_xyxy||current.point_xy).slice();next[i]=input.valueAsNumber;const valid=item.box_xyxy?next.every(Number.isFinite)&&0<=next[0]&&next[0]<next[2]&&next[2]<=384&&0<=next[1]&&next[1]<next[3]&&next[3]<=256:next.every(Number.isFinite)&&0<=next[0]&&next[0]<384&&0<=next[1]&&next[1]<256;input.setCustomValidity(valid?'':'Coordinates must stay within the input image');if(!valid)return;if(JSON.stringify(next)!==JSON.stringify(current.box_xyxy||current.point_xy))edit(()=>current[current.box_xyxy?'box_xyxy':'point_xy']=next)};l.append(input);grid.append(l)});$('geometry').append(grid)}}$('undo').disabled=!S.undo.length;$('redo').disabled=!S.redo.length;$('clearAll').disabled=!S.ready||S.blocked||S.transition||!S.doc.items.length;$('delete').disabled=!S.selected.size;$('delete').textContent=t('delete')+(S.selected.size>1?` (${S.selected.size})`:'');$('dedupe').disabled=$('dedupeQuick').disabled=!S.ready||S.blocked||S.transition||S.rows[0]?.image_id===S.id;$('dedupeUndo').disabled=$('dedupeUndoQuick').disabled=!S.ready||S.blocked||S.transition||!S.dedupe?.hidden?.[S.id]||!S.rows.length;$('confirm').disabled=!S.ready||S.blocked;$('uncertain').disabled=!S.ready||S.blocked;$('noBird').disabled=!S.ready||S.blocked;renderCanvas();}
function touch(){S.dirty=true;S.doc.status='draft';S.doc.decision='unassessed';S.doc.confirmed_by=null;S.doc.confirmed_at=null;S.serial++;cache();$('saveState').textContent=t('unsaved');render();clearTimeout(S.timer);if(!S.blocked)S.timer=setTimeout(()=>flush().catch(fail),700);}
function edit(fn){if(!S.doc||S.blocked||S.transition)return;S.undo.push(clone(S.doc));if(S.undo.length>100)S.undo.shift();S.redo=[];fn();touch();}
async function flush(action='draft'){clearTimeout(S.timer);if(S.saving){await S.saving;if(action==='draft'&&!S.dirty)return}if(!S.doc||action==='draft'&&!S.dirty)return;if(S.blocked)throw Error(t('conflict'));const id=S.id,snapshot=clone(S.doc),serial=S.serial,revision=S.rev;$('saveState').textContent=t('saving');const task=(async()=>{const result=await api('/api/z8-review/'+id,'PUT',{base_revision:revision,review:snapshot,actor:who(),action});if(id===S.id){S.rev=result.revision;S.r=result;if(S.serial===serial){S.doc=clone(result.review);S.dirty=false;localStorage.removeItem(recoveryKey())}else cache();$('saveState').textContent=S.dirty?t('unsaved'):t('saved');const row=S.rows.find(x=>x.image_id===id);Object.assign(row,{revision:result.revision,status:result.review.status,decision:result.review.decision,modified_count:result.review.diff.modified_count});renderQueue();render();}return result;})();S.saving=task;try{return await task}catch(e){cache();throw e}finally{S.saving=null}}
async function load(id,skipFlush=false){if(S.transition)return;if(!skipFlush)await flush();S.transition=true;S.ready=false;clearTimeout(S.timer);try{const record=await api('/api/z8-review/'+id);S.id=id;S.r=record;S.doc=clone(record.review);S.rev=record.revision;select();S.dirty=false;S.blocked=false;S.undo=[];S.redo=[];S.serial++;S.tool=entryTool();S.view={x:0,y:0,w:384,h:256};$('preview').replaceChildren();$('imageLoading').hidden=false;$('imageLoading').textContent=t('loading');clearNotice();$('canvasImage').setAttribute('href','/api/images/'+id+'/png');localStorage.setItem('fba-z8-last-image',id);const draftRaw=localStorage.getItem(recoveryKey());renderQueue();render();if(!record.baseline.items.length)notice(t('noCandidates'));if(draftRaw){let draft;try{draft=JSON.parse(draftRaw)}catch{}if(draft&&JSON.stringify(draft.review)!==JSON.stringify(S.doc))notice(t('localRecovery'),[[t('recover'),()=>{if(draft.revision!==S.rev){S.blocked=true;fail(Object.assign(Error(t('conflict')),{status:409}));return}S.undo.push(clone(S.doc));S.doc=clone(draft.review);touch();setTool(entryTool());clearNotice()}],[t('download'),()=>download(draft,id+'-local-review.json')],[t('ignore'),()=>{localStorage.removeItem(recoveryKey());clearNotice()}]])}document.querySelectorAll('[data-tool]').forEach(b=>b.classList.toggle('active',b.dataset.tool===S.tool));S.loupeImage=new Image();S.loupeImage.src='/api/images/'+id+'/png';S.pointers.clear();S.pinch=null;history.replaceState(null,'','#'+id);}finally{S.transition=false;}}
async function referenceDialog(){
  if(!S.doc||S.transition)return;
  const id=S.id,meta=await api('/api/images/'+S.id);
  if(id!==S.id)return;
  if(!meta.reference.available){toast(t('noReference'));return}
  const div=document.createElement('div'),hint=document.createElement('p'),status=document.createElement('p');
  hint.textContent=t('referenceHelp');status.textContent=t('loading');status.setAttribute('role','status');
  const viewer=document.createElement('div'),image=document.createElement('img'),label=document.createElement('label'),check=document.createElement('input');
  viewer.className='reference-viewer';image.alt=id+' '+t('reference');image.src='/api/images/'+id+'/reference';
  check.type='checkbox';check.checked=S.doc.reference_consulted;check.disabled=true;
  image.onload=()=>{status.textContent=meta.reference.width+' × '+meta.reference.height;check.disabled=false};
  image.onerror=()=>{status.textContent=t('referenceFailed');status.className='error';check.disabled=true};
  check.onchange=()=>{if(S.id===id)edit(()=>S.doc.reference_consulted=check.checked)};
  viewer.append(image);label.className='reference-consulted';label.append(check,document.createTextNode(t('referenceRead')));
  div.append(hint,status,viewer,label);dialog(id+' · '+t('reference'),div);
}
async function refresh(){
  const data=await api('/api/z8-review/dataset'+(simple?'?view=simple':''));
  const standby=new Set(data.standby_image_ids||[]);
  qaReviews=data.qa_reviews||{};
  const rows=qaView?data.images.filter(r=>Object.hasOwn(qaReviews,r.image_id)):
    simple?data.images.filter(r=>standby.has(r.image_id)===standbyView):data.images;
  if(qaView)rows.sort((a,b)=>qaReviews[a.image_id].order-qaReviews[b.image_id].order);
  S.rows=rows;
  if(simple){
    const qaLink=$('qaQueue'),total=Object.keys(qaReviews).length;
    qaLink.hidden=!total||standbyView;
    qaLink.textContent=qaView?(S.lang==='zh'?'返回主队列':'Main queue'):(S.lang==='zh'?'标注复核':'Annotation QA')+' ('+total+')';
    qaLink.href='?mode=simple'+(qaView?'':'&set=qa')+(S.lang==='en'?'&lang=en':'');
    const link=$('standbyQueue');
    link.hidden=!standby.size||qaView;
    link.textContent=standbyView?(S.lang==='zh'?'返回主队列':'Main queue'):(S.lang==='zh'?'多鸟备用':'Multi-bird standby')+' ('+standby.size+')';
    link.href='?mode=simple'+(standbyView?'':'&set=standby')+(S.lang==='en'?'&lang=en':'');
  }
  try{S.dedupe=await api('/api/z8-review/dedupe')}catch(e){if(e.status!==404)throw e}
  renderQueue();if(S.id){const latest=rows.find(x=>x.image_id===S.id);if(latest&&latest.revision>S.rev&&!S.saving&&!S.transition){if(S.dirty)fail(Object.assign(Error('conflict'),{status:409}));else notice(t('conflict'),[[t('reload'),()=>load(S.id).catch(fail)]])}}
}
function navigationIds(){if(simple)return S.rows.map(x=>x.image_id);const selected=new Set(S.filtered.map(x=>x.image_id));if(S.id)selected.add(S.id);return S.rows.filter(x=>selected.has(x.image_id)).map(x=>x.image_id);}
async function navigate(delta){const ids=navigationIds(),i=ids.indexOf(S.id),id=ids[i+delta];if(id)await load(id);else toast(t('finished'));}
async function complete(action='confirm'){if(!S.ready||S.blocked||S.transition)return;const invalid=$('geometry').querySelector('input:invalid');if(invalid){invalid.reportValidity();return}const presence=$('presence').value;if(action==='confirm'){if(!presence){toast(t('mustPresence'));return}if(!S.doc.items.length&&presence!=='absent'){toast(t('mustAbsent'));return}if(presence==='uncertain'||S.doc.items.some(x=>x.kind==='uncertain')){toast(t('chooseUncertain'));return}}S.transition=true;let ids,at;try{await flush();S.doc.presence=action==='uncertain'?(presence||'uncertain'):presence;ids=navigationIds();at=ids.indexOf(S.id);const saved=await flush(action);toast(t(saved.review.decision));}finally{S.transition=false}const next=ids.slice(at+1).concat(ids.slice(0,Math.max(0,at))).find(id=>needsReview(S.rows.find(x=>x.image_id===id)));if(next)await load(next);else toast(qaView&&S.rows.some(qaDeferred)?(S.lang==='zh'?'队列中仍有待回看的图片。':'Some images are deferred.'):t('finished'));}
function entryTool(){return S.continuous&&!S.doc.items.some(drawInMode)?'bird':'select';}
function setTool(tool){S.tool=tool;document.querySelectorAll('[data-tool]').forEach(b=>b.classList.toggle('active',b.dataset.tool===tool));renderCanvas();}
function point(event,matrix){const p=new DOMPoint(event.clientX,event.clientY);return p.matrixTransform(matrix||$('canvas').getScreenCTM().inverse());}
const clamp=(v,min,max)=>Math.max(min,Math.min(max,v));
function fit(){S.view={x:0,y:0,w:384,h:256};renderCanvas();}
function zoom(factor,p={x:S.view.x+S.view.w/2,y:S.view.y+S.view.h/2}){const old=S.view,w=clamp(old.w*factor,24,768),ratio=w/old.w;S.view={x:p.x-(p.x-old.x)*ratio,y:p.y-(p.y-old.y)*ratio,w,h:w*2/3};renderCanvas();}
function showLoupe(p){
  const canvas=$('touchLoupe'),im=S.loupeImage;if(!im?.complete||!im.naturalWidth)return;
  canvas.hidden=false;const c=canvas.getContext('2d');c.imageSmoothingEnabled=false;c.fillStyle='#090e13';c.fillRect(0,0,144,144);
  c.drawImage(im,p.x-12,p.y-12,24,24,0,0,144,144);c.strokeStyle='#9bffe0';c.lineWidth=1.5;c.beginPath();
  c.moveTo(62,72);c.lineTo(82,72);c.moveTo(72,62);c.lineTo(72,82);c.stroke();
}
function touchTarget(p){
  const unit=S.view.w/$('canvas').getBoundingClientRect().width,tol=13*unit,item=chosen();
  if(item?.box_xyxy&&(!simple||item.kind!=='eye')){const [a,b,c,d]=item.box_xyxy,corners=[[a,b],[c,b],[c,d],[a,d]];
    const ranked=corners.map((v,i)=>({id:item.id,handle:String(i),distance:Math.hypot(p.x-v[0],p.y-v[1])})).sort((a,b)=>a.distance-b.distance);
    if(ranked[0].distance<=tol)return ranked[0];}
  const candidates=S.doc.items.filter(drawInMode).map(x=>{
    if(x.point_xy||(simple&&x.kind==='eye')){
      const [x0,y0]=eyeCenter(x);return {id:x.id,distance:Math.hypot(p.x-x0,p.y-y0),area:0};
    }
    const [a,b,c,d]=x.box_xyxy,inside=a<=p.x&&p.x<=c&&b<=p.y&&p.y<=d;
    const dx=Math.max(a-p.x,0,p.x-c),dy=Math.max(b-p.y,0,p.y-d);
    return {id:x.id,distance:inside?Math.min(p.x-a,c-p.x,p.y-b,d-p.y):Math.hypot(dx,dy),area:(c-a)*(d-b),inside};});
  return candidates.filter(x=>x.distance<=tol).sort((a,b)=>a.distance-b.distance||a.area-b.area)[0]
    ||candidates.filter(x=>x.inside).sort((a,b)=>a.area-b.area)[0];
}
function gestureStart(e){
  if(!S.ready||S.blocked||S.transition||e.button!==0)return;
  S.pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});$('canvas').setPointerCapture(e.pointerId);e.preventDefault();
  if(S.pointers.size>=2){
    if(S.gesture?.doc)S.doc=S.gesture.doc;if(S.gesture?.type==='marquee')select(S.gesture.previous);S.gesture=null;$('preview').replaceChildren();$('touchLoupe').hidden=true;
    const [a,b]=[...S.pointers.values()],mid={x:(a.x+b.x)/2,y:(a.y+b.y)/2},matrix=$('canvas').getScreenCTM().inverse();
    S.pinch={distance:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)),matrix,view:clone(S.view),pivot:point({clientX:mid.x,clientY:mid.y},matrix)};renderCanvas();return;
  }
  if(S.pinch)return;
  const p=point(e),matrix=$('canvas').getScreenCTM().inverse();$('canvas').focus({preventScroll:true});
  if(S.space||S.tool==='pan')S.gesture={type:'pan',p,matrix,view:clone(S.view)};
  else if(S.tool==='select'){
    const target=e.target.closest('[data-id]'),hit=$('showZ8').checked?(e.pointerType==='touch'?touchTarget(p):{id:target?.dataset.id,handle:e.target.dataset.handle}):null;
    if(!hit?.id||e.shiftKey){
      const previous=[...S.selected],selected=e.shiftKey?previous:[];select(selected);
      S.gesture={type:'marquee',p,matrix,selected,previous,client:{x:e.clientX,y:e.clientY}};
    }else{
      select([hit.id]);const item=chosen();
      S.gesture=item?{type:'move',p,matrix,id:item.id,handle:hit.handle,doc:clone(S.doc),item:clone(item)}:null;
    }render();
  }else if(S.tool==='eye'){S.gesture={type:'eye',p,matrix};if(e.pointerType==='touch')showLoupe(p);}
  else S.gesture={type:'draw',p:{x:clamp(p.x,0,384),y:clamp(p.y,0,256)},matrix,tool:S.tool};
}
function gestureMove(e){
  if(S.pointers.has(e.pointerId))S.pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if(S.pinch){if(S.pointers.size<2)return;const [a,b]=[...S.pointers.values()],g=S.pinch,mid=point({clientX:(a.x+b.x)/2,clientY:(a.y+b.y)/2},g.matrix);
    const w=clamp(g.view.w*g.distance/Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)),24,768),ratio=w/g.view.w;
    S.view={x:g.pivot.x-(mid.x-g.view.x)*ratio,y:g.pivot.y-(mid.y-g.view.y)*ratio,w,h:w*2/3};renderCanvas();return;}
  const at=point(e);$('coordinates').textContent=`x ${at.x.toFixed(1)} · y ${at.y.toFixed(1)}`;const g=S.gesture;if(!g)return;
  const p=point(e,g.matrix);if(e.pointerType==='touch'&&g.type!=='pan')showLoupe(p);
  if(g.type==='pan'){S.view={...g.view,x:g.view.x-(p.x-g.p.x),y:g.view.y-(p.y-g.p.y)};renderCanvas();return}
  if(g.type==='marquee'){if($('showZ8').checked)previewMarquee(g,p);return}
  if(g.type==='eye'){g.p=p;return}
  if(g.type==='draw'){const x=clamp(p.x,0,384),y=clamp(p.y,0,256);$('preview').replaceChildren();svg('rect',{x:Math.min(g.p.x,x),y:Math.min(g.p.y,y),width:Math.abs(x-g.p.x),height:Math.abs(y-g.p.y),fill:'none',stroke:colors[g.tool]||colors.eye,'stroke-width':.8,'stroke-dasharray':'2 1'},$('preview'));return}
  const item=S.doc.items.find(x=>x.id===g.id),dx=p.x-g.p.x,dy=p.y-g.p.y;
  if(simple&&g.item.kind==='eye'){
    const [x,y]=eyeCenter(g.item),move=Math.hypot(dx,dy)>=0.25;
    item.box_xyxy=move?null:g.item.box_xyxy;
    item.point_xy=move?[clamp(Math.round((x+dx)*2)/2,0,383.5),clamp(Math.round((y+dy)*2)/2,0,255.5)]:g.item.point_xy;
  }else if(item.box_xyxy){let b=g.item.box_xyxy.slice();
    if(g.handle!==undefined){const corner=Number(g.handle);if(corner===0||corner===3)b[0]=clamp(b[0]+dx,0,b[2]-.5);else b[2]=clamp(b[2]+dx,b[0]+.5,384);if(corner===0||corner===1)b[1]=clamp(b[1]+dy,0,b[3]-.5);else b[3]=clamp(b[3]+dy,b[1]+.5,256);b=[clamp(b[0],0,383.5),clamp(b[1],0,255.5),clamp(b[2],.5,384),clamp(b[3],.5,256)];}
    else{const w=Math.min(384,b[2]-b[0]),h=Math.min(256,b[3]-b[1]),x=clamp(b[0]+dx,0,384-w),y=clamp(b[1]+dy,0,256-h);b=[x,y,x+w,y+h]}
    item.box_xyxy=b.map(x=>Math.round(x*2)/2);
  }else item.point_xy=[clamp(Math.round((g.item.point_xy[0]+dx)*2)/2,0,383.5),clamp(Math.round((g.item.point_xy[1]+dy)*2)/2,0,255.5)];renderCanvas();
}
function gestureEnd(e){
  S.pointers.delete(e.pointerId);$('touchLoupe').hidden=true;
  if(S.pinch){if(S.pointers.size===0)S.pinch=null;return;}
  const g=S.gesture;S.gesture=null;$('preview').replaceChildren();if(!g||g.type==='pan')return;const p=point(e,g.matrix);
  if(g.type==='marquee'){
    const dragged=Math.hypot(e.clientX-g.client.x,e.clientY-g.client.y)>=3;
    select(dragged&&$('showZ8').checked?[...g.selected,...marqueeItems(g.p,p)]:g.selected);render();return;
  }
  if(g.type==='eye'){
    const at=[clamp(p.x,0,383.99),clamp(p.y,0,255.99)];
    edit(()=>{
      const item={id:'n'+S.doc.next_id++,kind:'eye',box_xyxy:null,point_xy:at};
      S.doc.items.push(item);select([item.id]);
      S.doc.presence='present';
    });setTool('select');return;
  }
  if(g.type==='move'){if(JSON.stringify(g.doc.items)!==JSON.stringify(S.doc.items)){S.undo.push(g.doc);S.redo=[];touch()}else render();return}
  const box=[Math.min(g.p.x,clamp(p.x,0,384)),Math.min(g.p.y,clamp(p.y,0,256)),Math.max(g.p.x,clamp(p.x,0,384)),Math.max(g.p.y,clamp(p.y,0,256))].map(x=>Math.round(x*2)/2);
  if(box[2]-box[0]<.5||box[3]-box[1]<.5)return;const kind=g.tool==='eye_box'?'eye':g.tool,item={id:'n'+S.doc.next_id,kind,box_xyxy:box,point_xy:null};
  edit(()=>{S.doc.next_id++;S.doc.items.push(item);S.doc.presence=kind==='uncertain'?'uncertain':'present';select([item.id])});setTool(S.continuous?({bird:'head',head:'eye'}[g.tool]||'select'):'select');
}
function cancelGesture(e){S.pointers.delete(e.pointerId);if(S.gesture?.doc)S.doc=S.gesture.doc;if(S.gesture?.type==='marquee')select(S.gesture.previous);S.gesture=null;if(!S.pointers.size)S.pinch=null;$('preview').replaceChildren();$('touchLoupe').hidden=true;render();}
function remove(){if(!S.selected.size||S.gesture)return;const ids=new Set(S.selected);edit(()=>{S.doc.items=S.doc.items.filter(x=>!ids.has(x.id));select();});}
function clearAll(){if(!S.ready||S.blocked||S.transition||S.gesture||!S.doc?.items.length)return;edit(()=>{S.doc.items=[];select()});$('showBaseline').checked=false;setTool(simple?entryTool():'select');}
function undo(){if(!S.undo.length||S.blocked)return;S.redo.push(clone(S.doc));const next=S.undo.pop();next.next_id=Math.max(next.next_id,S.doc.next_id);S.doc=next;select();touch();}
function redo(){if(!S.redo.length||S.blocked)return;S.undo.push(clone(S.doc));S.doc=S.redo.pop();select();touch();}
async function duplicatePrevious(){
  if(!S.ready||S.blocked||S.transition||S.rows[0]?.image_id===S.id)return;
  const id=S.id;let result;
  S.transition=true;render();
  try{
    await flush();
    result=await api('/api/z8-review/dedupe','POST',{action:'previous',image_id:id});
    S.dedupe=result;S.hideDuplicates=true;localStorage.setItem('fba-z8-hide-duplicates','true');
  }catch(e){toast(e.message);return}
  finally{S.transition=false;render()}
  const position=S.rows.findIndex(row=>row.image_id===id);
  // Stay on the numbered order a human reviewer expects: the next line, unless
  // that line is itself excluded, in which case keep walking forward.
  const next=S.rows.slice(position+1).find(row=>inQueue(row)&&!result.hidden[row.image_id]);
  toast(`${t('repeatDone')}: ${id} → ${result.last_decision.previous_image_id}`);
  if(next){if(!S.filtered.some(row=>row.image_id===next.image_id)){$('search').value='';$('filter').value='all';renderQueue()}await load(next.image_id)}
  else renderQueue();
}
async function undoDuplicate(){
  if(!S.ready||S.blocked||S.transition)return;
  const id=S.id;let result;
  S.transition=true;render();
  try{await flush();result=await api('/api/z8-review/dedupe','POST',{action:'restore',image_id:id});S.dedupe=result}
  catch(e){toast(e.message)}
  finally{S.transition=false;render()}
  if(result)toast(`${t('restoreDone')}: ${id}`);
  if(result)renderQueue();
}
async function dedupeDialog(){
  if(S.transition)return;await flush();
  const data=await api('/api/z8-review/dedupe');S.dedupe=data;renderQueue();
  const div=document.createElement('div'),help=document.createElement('p'),summary=document.createElement('p'),label=document.createElement('label'),check=document.createElement('input'),scan=document.createElement('button');
  help.textContent=t('dedupeHelp');
  summary.textContent=data.stale?t('dedupeStale'):`${t('allRecords')}: ${S.rows.length} · ${t('duplicates')}: ${Object.keys(data.hidden).length} · ${t('checked')}: ${S.rows.filter(r=>r.status==='confirmed').length}`;
  check.id='hideDuplicates';check.type='checkbox';check.checked=S.hideDuplicates;
  check.onchange=()=>{S.hideDuplicates=check.checked;localStorage.setItem('fba-z8-hide-duplicates',String(S.hideDuplicates));renderQueue()};label.append(check,document.createTextNode(t('hideDuplicates')));
  scan.id='scanDuplicates';scan.textContent=t('scanDuplicates');
  const decide=async body=>{try{await api('/api/z8-review/dedupe','POST',body);await dedupeDialog()}catch(e){toast(e.message)}};
  scan.onclick=async()=>{scan.disabled=true;scan.textContent=t('dedupeScanning');try{await api('/api/z8-review/dedupe','POST',{action:'scan'});await dedupeDialog()}catch(e){toast(e.message);scan.disabled=false;scan.textContent=t('scanDuplicates')}};
  div.append(help,summary,label,document.createElement('br'),scan);
  if(S.id){
    const controls=document.createElement('div'),keep=document.createElement('button'),input=document.createElement('input'),hide=document.createElement('button'),title=document.createElement('p');
    title.textContent=S.id+(data.hidden[S.id]?' → '+data.hidden[S.id]:'');controls.className='actions';controls.style.marginTop='14px';
    keep.id='keepDuplicate';keep.textContent=t('keepImage');keep.onclick=()=>decide({action:'keep',image_id:S.id});
    input.id='duplicateRepresentative';input.placeholder=t('representative');input.setAttribute('aria-label',t('representative'));input.value=data.hidden[S.id]||'';
    hide.id='markDuplicate';hide.textContent=t('hideImage');hide.onclick=()=>decide({action:'hide',image_id:S.id,representative:input.value.trim()});
    controls.append(keep,input,hide);div.append(title,controls);
  }
  const groups=document.createElement('div');groups.className='dedupe-groups';
  // Expanding a candidate family loads its thumbnails lazily.
  const families=data.candidate_groups||[];
  for(const family of families){
    const details=document.createElement('details'),title=document.createElement('summary');title.textContent=family.join(', ');details.append(title);
    details.ontoggle=()=>{if(!details.open||details.dataset.loaded)return;details.dataset.loaded='1';const grid=document.createElement('div');grid.className='dedupe-thumbnails';
      for(const id of family){const card=document.createElement('div'),image=document.createElement('img'),button=document.createElement('button');image.src='/api/images/'+id+'/png';image.alt=id;image.loading='lazy';button.textContent=id+(data.hidden[id]?' → '+data.hidden[id]:'');button.onclick=()=>{$('dialog').close();load(id).catch(fail)};card.append(image,button);grid.append(card)}details.append(grid)};
    groups.append(details);
  }
  div.append(groups);if($('dialog').open){$('dialogTitle').textContent=t('dedupeManage');$('dialogBody').replaceChildren(div)}else dialog(t('dedupeManage'),div);
}
function dialog(title,content){$('dialogTitle').textContent=title;$('dialogBody').replaceChildren();if(typeof content==='string'){const p=document.createElement('p');p.textContent=content;$('dialogBody').append(p)}else $('dialogBody').append(content);$('dialog').showModal();}
async function exportsDialog(){await flush();const div=document.createElement('div');div.className='actions';for(const [scope,label] of [['usable','exportUsable'],['confirmed','exportConfirmed'],['uncertain','exportUncertain'],['all','exportAll']]){const a=document.createElement('a');a.href='/api/z8-review/export?scope='+scope;a.textContent=t(label);a.style.display='block';a.style.margin='8px';div.append(a)}const b=document.createElement('button');b.textContent=t('backup');b.onclick=async()=>{try{const result=await api('/api/backup','POST',{});toast(t('backupDone')+result.file)}catch(e){fail(e)}};div.append(b);dialog(t('export'),div);}
async function historyDialog(){await flush();const data=await api('/api/z8-review/'+S.id+'/history');const div=document.createElement('div');if(!data.history.length)div.textContent=t('historyEmpty');for(const row of data.history){const p=document.createElement('p');p.textContent=`r${row.revision} · ${row.actor.id} (${row.actor.kind}) · ${t(row.review.decision)} · ${row.created}`;const button=document.createElement('button');button.textContent='JSON';button.onclick=()=>download(row,`${S.id}-review-r${row.revision}.json`);p.append(' ',button);div.append(p)}dialog(t('history'),div);}
document.querySelectorAll('#mobileNav [data-panel]').forEach(b=>b.onclick=()=>panel(b.dataset.panel));
$('actor').value=localStorage.getItem('fba-z8-actor')||'reviewer-local';$('actor').onchange=()=>localStorage.setItem('fba-z8-actor',$('actor').value);
$('language').onchange=()=>{S.lang=$('language').value;localStorage.setItem('fba-z8-language',S.lang);translate()};
for(const id of ['search','filter'])$(id).addEventListener(id==='search'?'input':'change',()=>{S.limit=70;renderQueue()});$('more').onclick=()=>{S.limit+=70;renderQueue()};
$('previous').onclick=()=>navigate(-1).catch(fail);$('next').onclick=()=>navigate(1).catch(fail);$('confirm').onclick=()=>complete().catch(fail);$('uncertain').onclick=()=>complete('uncertain').catch(fail);
$('noBird').onclick=()=>{if(!S.ready||S.blocked)return;const confirmAbsent=async()=>{edit(()=>{S.doc.items=[];S.doc.presence='absent';select()});await complete().catch(fail)};if(!S.doc.items.length){confirmAbsent();return}const div=document.createElement('div'),p=document.createElement('p'),back=document.createElement('button'),yes=document.createElement('button');p.textContent=t('emptyConfirm');back.textContent=t('cancel');yes.textContent=t('confirmAbsent');back.onclick=()=>$('dialog').close();yes.onclick=()=>{$('dialog').close();confirmAbsent()};div.append(p,back,yes);dialog(t('noBird'),div)};
$('presence').onchange=()=>edit(()=>S.doc.presence=$('presence').value||null);$('notes').oninput=()=>{const value=$('notes').value;edit(()=>S.doc.notes=value)};
$('restore').onclick=()=>{edit(()=>{S.doc.items=clone(S.r.baseline.items);S.doc.presence=null;select()});toast(t('restored'))};$('clearAll').onclick=clearAll;$('delete').onclick=remove;$('undo').onclick=undo;$('redo').onclick=redo;
$('continuous').onchange=()=>{S.continuous=$('continuous').checked;localStorage.setItem('fba-z8-continuous',String(S.continuous))};
$('showZ8').onchange=()=>{select();render()};$('showBaseline').onchange=renderCanvas;$('fit').onclick=fit;$('zoomIn').onclick=()=>zoom(.8);$('zoomOut').onclick=()=>zoom(1.25);
document.querySelectorAll('[data-tool]').forEach(b=>b.onclick=()=>setTool(b.dataset.tool));$('canvas').addEventListener('pointerdown',gestureStart);$('canvas').addEventListener('pointermove',gestureMove);$('canvas').addEventListener('pointerup',gestureEnd);$('canvas').addEventListener('pointercancel',cancelGesture);$('canvas').addEventListener('contextmenu',e=>e.preventDefault());$('canvas').addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.15:1/1.15,point(e))},{passive:false});
$('canvasImage').addEventListener('load',()=>{S.ready=true;$('imageLoading').hidden=true;render()});$('canvasImage').addEventListener('error',()=>{S.ready=false;$('imageLoading').hidden=false;$('imageLoading').textContent=t('loadFailed');render()});
$('logout').onclick=async()=>{try{await flush();const response=await fetch('/logout',{method:'POST'});if(!response.ok)throw Error('HTTP '+response.status);location.assign('/login')}catch(e){fail(e)}};
$('dedupe').onclick=$('dedupeQuick').onclick=()=>duplicatePrevious().catch(e=>toast(e.message));$('dedupeUndo').onclick=$('dedupeUndoQuick').onclick=()=>undoDuplicate().catch(e=>toast(e.message));$('dedupeUndoQuick').title=$('dedupeUndo').title=t('restoreHelp');$('dedupe').title=$('dedupeQuick').title=t('repeatPreviousHelp');$('dedupeManage').onclick=()=>dedupeDialog().catch(e=>toast(e.message));
$('reference').onclick=()=>referenceDialog().catch(fail);
$('help').onclick=()=>{const div=document.createElement('div'),p=document.createElement('p'),a=document.createElement('a');p.textContent=t('helpText');a.href='/annotate';a.target='_blank';a.textContent=t('oldTool');a.hidden=S.remote;const label=document.createElement('label'),input=document.createElement('input');label.textContent=t('actor')+' ';input.value=$('actor').value;input.maxLength=80;input.oninput=()=>{$('actor').value=input.value;localStorage.setItem('fba-z8-actor',input.value)};label.append(input);div.append(p,label,document.createElement('br'),a);dialog(t('help'),div)};$('export').onclick=()=>exportsDialog().catch(fail);$('history').onclick=()=>historyDialog().catch(fail);$('closeDialog').onclick=()=>$('dialog').close();
document.addEventListener('keydown',e=>{if($('dialog').open||['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(e.key==='Escape'){e.preventDefault();if(S.gesture)cancelGesture(e);select();render();return}if(S.gesture)return;if(e.code==='Space'){S.space=true;e.preventDefault();renderCanvas();return}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();e.shiftKey?redo():undo();return}if(e.key==='Delete'||e.key==='Backspace'){e.preventDefault();remove();return}const tools={v:'select',b:'bird',h:'head',e:'eye',r:'eye_box',u:'uncertain'};if(tools[e.key.toLowerCase()]){setTool(tools[e.key.toLowerCase()]);return}if(e.key==='f'){fit();return}if(e.key==='Enter'){e.preventDefault();complete().catch(fail)}if(e.key==='ArrowLeft'){e.preventDefault();navigate(-1).catch(fail)}if(e.key==='ArrowRight'){e.preventDefault();navigate(1).catch(fail)}});document.addEventListener('keyup',e=>{if(e.code==='Space'){S.space=false;renderCanvas()}});window.addEventListener('blur',()=>{S.space=false;renderCanvas()});window.addEventListener('beforeunload',e=>{if(S.dirty){cache();e.preventDefault();e.returnValue=''}});
async function boot(){
  if(simple){
    document.body.classList.add('simple');S.hideDuplicates=false;S.lang=params.get('lang')==='en'?'en':'zh';
    const link=$('moreTools');link.hidden=false;link.textContent=S.lang==='zh'?'完整工具':'Full editor';
    if(qaView)document.body.classList.add('qa');
    document.querySelector('header').append($('standbyQueue'),$('qaQueue'),link);
  }
  translate();try{const health=await api('/api/health');if(!health.features?.includes('z8-correction-v1'))throw Error('Restart the annotation service to load the updated software.');S.workspace=health.workspace_id;S.remote=!!health.remote_access;$('logout').hidden=!S.remote;await refresh();const hash=location.hash.slice(1),last=localStorage.getItem('fba-z8-last-image');const rows=S.rows.filter(inQueue);const first=simple||queueIds?S.filtered.find(needsReview)||S.filtered[0]:rows[0];const id=[hash,simple?null:last,first?.image_id].find(x=>rows.some(r=>r.image_id===x));if(id)await load(id);setInterval(()=>refresh().catch(()=>{}),12000);}catch(e){notice(e.message);}}
boot();
