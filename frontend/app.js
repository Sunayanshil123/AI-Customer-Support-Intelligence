const $=id=>document.getElementById(id);

function ex(text){$("msg").value=text}

async function predict(){
  const url=$("url").value.trim();
  const text=$("msg").value.trim();
  if(!url||!text){$("status").textContent="Enter API URL and message.";return}

  $("go").disabled=true;
  $("status").textContent="Running ML prediction...";

  try{
    const r=await fetch(url,{
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({text})
    });

    const d=await r.json();
    if(!r.ok) throw new Error(d.detail?JSON.stringify(d.detail):"HTTP "+r.status);

    const c=Number(d.intent_confidence??d.confidence??0);
    const p=Math.max(0,Math.min(100,c*100));

    $("empty").classList.add("hidden");
    $("out").classList.remove("hidden");
    $("badge").textContent="SUCCESS";
    $("badge").style.cssText="background:#eafaf0;color:#16803b";
    $("intent").textContent=d.intent??"—";
    $("priority").textContent=d.priority??"—";
    $("sentiment").textContent=d.sentiment??"—";
    $("conf").textContent=p.toFixed(2)+"%";
    $("bar").style.width=p+"%";
    $("action").textContent=d.suggested_action??"—";
    $("raw").textContent=JSON.stringify(d,null,2);
    $("status").textContent="Prediction completed.";
  }catch(e){
    $("status").textContent="Error: "+e.message;
    $("badge").textContent="ERROR";
  }finally{
    $("go").disabled=false;
  }
}
