const fileInput=document.getElementById("fileInput");
const browseButton=document.getElementById("browseButton");
const dropZone=document.getElementById("dropZone");
const removeButton=document.getElementById("removeButton");
const analyzeButton=document.getElementById("analyzeButton");
const emptyState=document.getElementById("emptyState");
const previewState=document.getElementById("previewState");
const previewImage=document.getElementById("previewImage");
const resultsEmpty=document.getElementById("resultsEmpty");
const loadingState=document.getElementById("loadingState");
const resultState=document.getElementById("resultState");
const resultStatus=document.getElementById("resultStatus");
const overlayImage=document.getElementById("overlayImage");
const toast=document.getElementById("toast");
let selectedFile=null;
let previewUrl=null;
const typeColors={dent:"#e6194b",scratch:"#3cb44b",crack:"#ffe119","glass shatter":"#0082c8","lamp broken":"#f58231","tire flat":"#911eb4"};

browseButton.addEventListener("click",()=>fileInput.click());
dropZone.addEventListener("click",(event)=>{if(!selectedFile&&event.target!==browseButton)fileInput.click()});
fileInput.addEventListener("change",()=>selectFile(fileInput.files[0]));
removeButton.addEventListener("click",(event)=>{event.stopPropagation();resetSelection()});
dropZone.addEventListener("dragover",(event)=>{event.preventDefault();dropZone.classList.add("dragover")});
dropZone.addEventListener("dragleave",()=>dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop",(event)=>{event.preventDefault();dropZone.classList.remove("dragover");selectFile(event.dataTransfer.files[0])});

function selectFile(file){
  if(!file)return;
  if(!["image/jpeg","image/png","image/webp"].includes(file.type)){showToast("Please choose a JPG, PNG or WEBP image.");return}
  if(file.size>10*1024*1024){showToast("That image is larger than 10 MB.");return}
  selectedFile=file;
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  previewUrl=URL.createObjectURL(file);
  previewImage.src=previewUrl;emptyState.hidden=true;previewState.hidden=false;analyzeButton.disabled=false;resetResults();
  analyzeButton.scrollIntoView({block:"nearest",inline:"nearest"});
}
function resetSelection(){
  selectedFile=null;fileInput.value="";
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  previewUrl=null;previewImage.removeAttribute("src");previewState.hidden=true;emptyState.hidden=false;analyzeButton.disabled=true;resetResults();
}
function resetResults(){
  resultState.hidden=true;loadingState.hidden=true;resultsEmpty.hidden=false;
  resultStatus.textContent="Waiting for image";resultStatus.className="result-status";
}
analyzeButton.addEventListener("click",analyze);
async function analyze(){
  if(!selectedFile)return;
  analyzeButton.disabled=true;analyzeButton.querySelector("span").textContent="Analyzing…";
  resultsEmpty.hidden=true;resultState.hidden=true;loadingState.hidden=false;
  resultStatus.textContent="Processing";resultStatus.className="result-status";
  const form=new FormData();form.append("file",selectedFile);
  try{
    const response=await fetch("/predict?return_mask=true",{method:"POST",body:form});
    if(!response.ok){const error=await response.json().catch(()=>({detail:"Analysis failed."}));throw new Error(error.detail||"Analysis failed.");}
    renderResults(await response.json());
  }catch(error){
    resetResults();resultStatus.textContent="Error";resultStatus.className="result-status error";showToast(error.message);
  }finally{
    analyzeButton.disabled=!selectedFile;analyzeButton.querySelector("span").textContent="Analyze damage";
  }
}
function renderResults(data){
  loadingState.hidden=true;resultState.hidden=false;
  resultStatus.textContent="Analysis complete";resultStatus.className="result-status complete";
  document.getElementById("damagedArea").textContent=`${Number(data.total_damaged_area_percent||0).toFixed(1)}%`;
  const summaryText=document.getElementById("summaryText"),statusIcon=document.getElementById("statusIcon");
  if(data.damage_detected){
    summaryText.textContent=`${data.num_damages} damage ${data.num_damages===1?"area":"areas"} detected`;
    statusIcon.innerHTML='<svg viewBox="0 0 24 24"><path d="M12 3 3.8 19h16.4L12 3Z"/><path d="M12 9v4m0 3v.1"/></svg>';
  }else{
    summaryText.textContent="No damage detected";
    statusIcon.innerHTML='<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m8 12 2.5 2.5L16 9"/></svg>';
  }
  overlayImage.src=`data:image/png;base64,${data.overlay_png_base64}`;
  const findings=document.getElementById("findings");findings.innerHTML="";
  const items=data.damages||[];
  document.getElementById("findingCount").textContent=`${items.length} ${items.length===1?"item":"items"}`;
  if(!items.length){
    findings.innerHTML='<div class="finding"><i style="background:#48b58c"></i><div><strong>No findings</strong><span>The model found no significant damage</span></div></div>';
  }else{
    items.forEach(damage=>{
      const card=document.createElement("div");card.className="finding";
      card.innerHTML=`<i style="background:${typeColors[damage.type]||"#f28c28"}"></i><div><strong>${escapeHtml(damage.type)}</strong><span>${Number(damage.area_percent).toFixed(2)}% of image</span></div><b>${Math.round(Number(damage.confidence)*100)}%</b>`;
      findings.appendChild(card);
    });
  }
}
function escapeHtml(value){const div=document.createElement("div");div.textContent=value;return div.innerHTML}
function showToast(message){toast.textContent=message;toast.hidden=false;clearTimeout(showToast.timer);showToast.timer=setTimeout(()=>{toast.hidden=true},4200)}
