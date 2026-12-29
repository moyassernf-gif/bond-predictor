# -*- coding: utf-8 -*-
"""Bond Predictor - Streamlit app (Chemistry x Machine Learning)
Run:  pip install streamlit scikit-learn pandas matplotlib
      streamlit run app.py
The Decision Tree is TRAINED inside this file from the 70 labelled examples.
No if/else decides the bond type: the trained model does.
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from sklearn.tree import DecisionTreeClassifier, plot_tree

NONPOLAR_MAX, POLAR_MAX = 0.4, 1.7   # only used to show the "simple rule" for comparison

ELEMENTS = {
    "H": ("Hydrogen", 2.20, 0), "He": ("Helium", None, 0), "Li": ("Lithium", 0.98, 1),
    "Be": ("Beryllium", 1.57, 1), "B": ("Boron", 2.04, 0), "C": ("Carbon", 2.55, 0),
    "N": ("Nitrogen", 3.04, 0), "O": ("Oxygen", 3.44, 0), "F": ("Fluorine", 3.98, 0),
    "Ne": ("Neon", None, 0), "Na": ("Sodium", 0.93, 1), "Mg": ("Magnesium", 1.31, 1),
    "Al": ("Aluminium", 1.61, 1), "Si": ("Silicon", 1.90, 0), "P": ("Phosphorus", 2.19, 0),
    "S": ("Sulfur", 2.58, 0), "Cl": ("Chlorine", 3.16, 0), "Ar": ("Argon", None, 0),
    "K": ("Potassium", 0.82, 1), "Ca": ("Calcium", 1.00, 1), "Sc": ("Scandium", 1.36, 1),
    "Ti": ("Titanium", 1.54, 1), "V": ("Vanadium", 1.63, 1), "Cr": ("Chromium", 1.66, 1),
    "Mn": ("Manganese", 1.55, 1), "Fe": ("Iron", 1.83, 1), "Co": ("Cobalt", 1.88, 1),
    "Ni": ("Nickel", 1.91, 1), "Cu": ("Copper", 1.90, 1), "Zn": ("Zinc", 1.65, 1),
    "Ga": ("Gallium", 1.81, 1), "Ge": ("Germanium", 2.01, 0), "As": ("Arsenic", 2.18, 0),
    "Se": ("Selenium", 2.55, 0), "Br": ("Bromine", 2.96, 0), "Kr": ("Krypton", 3.00, 0),
    "Rb": ("Rubidium", 0.82, 1), "Sr": ("Strontium", 0.95, 1), "Y": ("Yttrium", 1.22, 1),
    "Zr": ("Zirconium", 1.33, 1), "Nb": ("Niobium", 1.60, 1), "Mo": ("Molybdenum", 2.16, 1),
    "Tc": ("Technetium", 1.90, 1), "Ru": ("Ruthenium", 2.20, 1), "Rh": ("Rhodium", 2.28, 1),
    "Pd": ("Palladium", 2.20, 1), "Ag": ("Silver", 1.93, 1), "Cd": ("Cadmium", 1.69, 1),
    "In": ("Indium", 1.78, 1), "Sn": ("Tin", 1.96, 1), "Sb": ("Antimony", 2.05, 0),
    "Te": ("Tellurium", 2.10, 0), "I": ("Iodine", 2.66, 0), "Xe": ("Xenon", 2.60, 0),
    "Cs": ("Caesium", 0.79, 1), "Ba": ("Barium", 0.89, 1), "La": ("Lanthanum", 1.10, 1),
    "Ce": ("Cerium", 1.12, 1), "Pr": ("Praseodymium", 1.13, 1), "Nd": ("Neodymium", 1.14, 1),
    "Pm": ("Promethium", None, 1), "Sm": ("Samarium", 1.17, 1), "Eu": ("Europium", None, 1),
    "Gd": ("Gadolinium", 1.20, 1), "Tb": ("Terbium", 1.10, 1), "Dy": ("Dysprosium", 1.22, 1),
    "Ho": ("Holmium", 1.23, 1), "Er": ("Erbium", 1.24, 1), "Tm": ("Thulium", 1.25, 1),
    "Yb": ("Ytterbium", None, 1), "Lu": ("Lutetium", 1.27, 1), "Hf": ("Hafnium", 1.30, 1),
    "Ta": ("Tantalum", 1.50, 1), "W": ("Tungsten", 2.36, 1), "Re": ("Rhenium", 1.90, 1),
    "Os": ("Osmium", 2.20, 1), "Ir": ("Iridium", 2.20, 1), "Pt": ("Platinum", 2.28, 1),
    "Au": ("Gold", 2.54, 1), "Hg": ("Mercury", 2.00, 1), "Tl": ("Thallium", 1.62, 1),
    "Pb": ("Lead", 2.33, 1), "Bi": ("Bismuth", 2.02, 1), "Po": ("Polonium", 2.00, 1),
    "At": ("Astatine", 2.20, 0), "Rn": ("Radon", None, 0), "Fr": ("Francium", None, 1),
    "Ra": ("Radium", 0.90, 1), "Ac": ("Actinium", 1.10, 1), "Th": ("Thorium", 1.30, 1),
    "Pa": ("Protactinium", 1.50, 1), "U": ("Uranium", 1.38, 1), "Np": ("Neptunium", 1.36, 1),
    "Pu": ("Plutonium", 1.28, 1), "Am": ("Americium", 1.30, 1), "Cm": ("Curium", 1.30, 1),
    "Bk": ("Berkelium", 1.30, 1), "Cf": ("Californium", 1.30, 1), "Es": ("Einsteinium", 1.30, 1),
    "Fm": ("Fermium", 1.30, 1), "Md": ("Mendelevium", 1.30, 1), "No": ("Nobelium", 1.30, 1),
    "Lr": ("Lawrencium", None, 1), "Rf": ("Rutherfordium", None, 1), "Db": ("Dubnium", None, 1),
    "Sg": ("Seaborgium", None, 1), "Bh": ("Bohrium", None, 1), "Hs": ("Hassium", None, 1),
    "Mt": ("Meitnerium", None, 1), "Ds": ("Darmstadtium", None, 1), "Rg": ("Roentgenium", None, 1),
    "Cn": ("Copernicium", None, 1), "Nh": ("Nihonium", None, 1), "Fl": ("Flerovium", None, 1),
    "Mc": ("Moscovium", None, 1), "Lv": ("Livermorium", None, 1), "Ts": ("Tennessine", None, 0),
    "Og": ("Oganesson", None, 0),
}

# Elements with a caution or no value (shown in the app)
NOTES = {
    "He": "Noble gas: no Pauling electronegativity value exists.",
    "Ne": "Noble gas: no Pauling electronegativity value exists.",
    "Ar": "Noble gas: no Pauling electronegativity value exists.",
    "Rn": "Radon: no reliable Pauling value in the main data tables.",
    "Fr": "Francium: no reliable Pauling value (only an old estimate of about 0.7).",
    "Pm": "Promethium: no reliable single value, only a range of 1.1 to 1.2.",
    "Eu": "Europium: no reliable single value, only a range of 1.1 to 1.2.",
    "Yb": "Ytterbium: no reliable single value, only a range of 1.1 to 1.2.",
    "Kr": "Noble gas: a value is listed, but krypton forms very few compounds.",
    "Xe": "Noble gas: a value is listed, but xenon forms very few compounds.",
    "Tb": "Terbium: sources disagree (1.1 or about 1.2).",
    "Pb": "Lead: 2.33 is the Pb(IV) value. Some tables list 1.87 for Pb(II).",
    "Tc": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Po": "Radioactive element: this value is likely an estimate or extrapolation.",
    "At": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Ra": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Ac": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Pa": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Np": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Pu": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Am": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Cm": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Bk": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Cf": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Es": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Fm": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Md": "Radioactive element: this value is likely an estimate or extrapolation.",
    "No": "Radioactive element: this value is likely an estimate or extrapolation.",
    "Lr": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Rf": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Db": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Sg": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Bh": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Hs": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Mt": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Ds": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Rg": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Cn": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Nh": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Fl": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Mc": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Lv": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Ts": "Synthetic superheavy element: no Pauling electronegativity value exists.",
    "Og": "Synthetic superheavy element: no Pauling electronegativity value exists.",
}

# =====================================================================
# 3. TRAINING DATA  (element 1, element 2, correct bond type)
#    These are the "questions and answers" the model studies.
#    Add a row  ("Mg", "I", "ionic")  and the model retrains automatically.
# =====================================================================
TRAINING_EXAMPLES = [
    # ionic
    ("Na", "Cl", "ionic"), ("K", "Cl", "ionic"), ("K", "F", "ionic"), ("Li", "F", "ionic"),
    ("Na", "F", "ionic"), ("Mg", "O", "ionic"), ("Ca", "O", "ionic"), ("Ca", "Cl", "ionic"),
    ("Ba", "O", "ionic"), ("Na", "Br", "ionic"), ("K", "Br", "ionic"), ("Li", "Cl", "ionic"),
    ("Cs", "F", "ionic"), ("Cs", "Cl", "ionic"), ("Rb", "Cl", "ionic"), ("Mg", "Cl", "ionic"),
    ("Ca", "F", "ionic"), ("Na", "O", "ionic"), ("Mg", "F", "ionic"), ("Sr", "Cl", "ionic"),
    ("K", "I", "ionic"), ("Na", "I", "ionic"), ("Li", "Br", "ionic"), ("Mg", "Br", "ionic"),
    ("Mg", "S", "ionic"), ("Al", "F", "ionic"),
    # polar covalent
    ("H", "Cl", "polar"), ("H", "F", "polar"), ("H", "Br", "polar"), ("H", "I", "polar"),
    ("H", "O", "polar"), ("H", "N", "polar"), ("C", "O", "polar"), ("C", "N", "polar"),
    ("C", "Cl", "polar"), ("C", "F", "polar"), ("N", "F", "polar"), ("N", "O", "polar"),
    ("S", "O", "polar"), ("P", "Cl", "polar"), ("Si", "O", "polar"), ("Si", "Cl", "polar"),
    ("B", "F", "polar"), ("B", "O", "polar"), ("S", "F", "polar"), ("P", "O", "polar"),
    ("O", "F", "polar"), ("Cl", "F", "polar"), ("Si", "F", "polar"), ("P", "F", "polar"),
    # nonpolar covalent
    ("H", "H", "nonpolar"), ("O", "O", "nonpolar"), ("N", "N", "nonpolar"), ("F", "F", "nonpolar"),
    ("Cl", "Cl", "nonpolar"), ("Br", "Br", "nonpolar"), ("I", "I", "nonpolar"), ("C", "H", "nonpolar"),
    ("C", "C", "nonpolar"), ("S", "S", "nonpolar"), ("P", "P", "nonpolar"), ("C", "S", "nonpolar"),
    ("H", "P", "nonpolar"), ("C", "I", "nonpolar"), ("Br", "I", "nonpolar"), ("N", "Cl", "nonpolar"),
    ("Br", "Cl", "nonpolar"), ("C", "Se", "nonpolar"), ("S", "Se", "nonpolar"), ("As", "H", "nonpolar"),
]


FEATURES = ["EN_low", "EN_high", "dEN", "metal_low", "metal_high"]

def features(a, b):
    first, second = sorted([a, b], key=lambda s: (ELEMENTS[s][1], -ELEMENTS[s][2]))
    _, x, m1 = ELEMENTS[first]
    _, y, m2 = ELEMENTS[second]
    return [x, y, abs(x - y), m1, m2]

def simple_rule(d):
    return "nonpolar" if d <= NONPOLAR_MAX else ("polar" if d < POLAR_MAX else "ionic")

def en_text(sym):
    v = ELEMENTS[sym][1]
    return "no Pauling value" if v is None else f"{v:.2f}"

@st.cache_resource
def train_model():
    X = pd.DataFrame([features(a, b) for a, b, _ in TRAINING_EXAMPLES], columns=FEATURES)
    y = [label for *_, label in TRAINING_EXAMPLES]
    return DecisionTreeClassifier(random_state=42).fit(X, y)

model = train_model()

LABELS = {"nonpolar": "Nonpolar covalent", "polar": "Polar covalent", "ionic": "Ionic bond"}
EXPLAIN = {
    "nonpolar": "The two atoms pull the shared electrons almost equally, so the electrons are shared evenly.",
    "polar": "One atom pulls the shared electrons harder, so partial charges (δ+ and δ−) appear.",
    "ionic": "One atom pulls the electrons much harder, so an electron transfers and ions form.",
}


# =====================================================================
# ANIMATIONS: four small interactive pictures that explain the prediction
# (plain HTML + JavaScript drawn inside the page, nothing to install)
# =====================================================================
FEATURE_LABELS = ["EN (lower)", "EN (higher)", "ΔEN", "metal (lower)", "metal (higher)"]

def _ordered(a, b):
    return sorted([a, b], key=lambda s: (ELEMENTS[s][1], -ELEMENTS[s][2]))

def _page(inner, script, data, text_color):
    return ("<html><body style=\"margin:0;font-family:system-ui,'Segoe UI',Arial,sans-serif;"
            "color:" + text_color + ";background:transparent\">" + inner +
            "<script>var D=" + json.dumps(data) + ";" + script + "</script></body></html>")

JS_ELECTRONS = r"""
var cv=document.getElementById('c'),g=cv.getContext('2d'),W=cv.width,H=cv.height,t0=null;
var A1='#3B82F6',A2='#F97316',TAU=6.2832;
function ease(x){return x<0?0:(x>1?1:x*x*(3-2*x));}
function atom(x,y,r,col,sym,badge){
  var gr=g.createRadialGradient(x-r*0.3,y-r*0.3,r*0.1,x,y,r);
  gr.addColorStop(0,'rgba(255,255,255,0.45)');gr.addColorStop(1,col);
  g.beginPath();g.arc(x,y,r,0,TAU);g.fillStyle=col;g.fill();
  g.beginPath();g.arc(x,y,r,0,TAU);g.fillStyle=gr;g.fill();
  g.fillStyle='#FFFFFF';g.font='bold 26px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(sym,x,y);
  if(badge){g.beginPath();g.arc(x+r*0.78,y-r*0.78,13,0,TAU);g.fillStyle='#FFFFFF';g.fill();
    g.lineWidth=2;g.strokeStyle=col;g.stroke();g.fillStyle=col;g.font='bold 18px system-ui,Arial';g.fillText(badge,x+r*0.78,y-r*0.78+1);}
}
function electron(x,y){g.beginPath();g.arc(x,y,7,0,TAU);g.fillStyle='#FACC15';g.fill();g.lineWidth=1.5;g.strokeStyle='#92400E';g.stroke();}
function note(txt){g.fillStyle=D.text;g.font='16px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(txt,W/2,H-22);}
function frame(ts){
  if(t0===null)t0=ts; var t=(ts-t0)/1000; g.clearRect(0,0,W,H);
  var y=150,r1=44,r2=48,x1=200,x2=520;
  if(D.type==='ionic'){
    var p=t%9, close=ease((p-4.6)/1.2)*26, X1=x1+close, X2=x2-close, ions=p>4.2, ex,ey;
    if(p<2.2){var a=p*3;ex=X1+(r1+18)*Math.cos(a);ey=y+(r1+18)*Math.sin(a);}
    else if(p<4.2){var u=ease((p-2.2)/2.0),a0=2.2*3,sx=X1+(r1+18)*Math.cos(a0),sy=y+(r1+18)*Math.sin(a0),tx=X2-(r2+18),ty=y;
      ex=sx+(tx-sx)*u;ey=sy+(ty-sy)*u-70*Math.sin(Math.PI*u);}
    else{var an=Math.PI+(p-4.2)*3;ex=X2+(r2+18)*Math.cos(an);ey=y+(r2+18)*Math.sin(an);}
    atom(X1,y,r1,A1,D.lo,ions?'+':null);atom(X2,y,r2,A2,D.hi,ions?'\u2212':null);electron(ex,ey);
    if(ions){g.strokeStyle=D.text;g.globalAlpha=0.5;g.setLineDash([6,6]);g.beginPath();g.moveTo(X1+r1+4,y);g.lineTo(X2-r2-4,y);g.stroke();g.setLineDash([]);g.globalAlpha=1;}
    note(p<2.2?'1. Two neutral atoms. '+D.lo+' has one outer electron to give.':(p<4.2?'2. '+D.hi+' pulls so hard that the electron jumps across.':'3. Ions form (+ and \u2212) and attract each other: the ionic bond.'));
  } else {
    var sh=D.type==='polar'?Math.min(1,D.den/1.7)*70:0, cx=(x1+x2)/2+sh;
    g.save();g.translate(cx,y);g.scale(2.0,0.8);
    var cg=g.createRadialGradient(0,0,5,0,0,110);cg.addColorStop(0,'rgba(250,204,21,0.50)');cg.addColorStop(1,'rgba(250,204,21,0)');
    g.fillStyle=cg;g.beginPath();g.arc(0,0,110,0,TAU);g.fill();g.restore();
    atom(x1,y,r1,A1,D.lo,null);atom(x2,y,r2,A2,D.hi,null);
    var a=t*2.2;for(var k=0;k<2;k++){electron(cx+150*Math.cos(a+k*Math.PI),y+55*Math.sin(a+k*Math.PI));}
    if(D.type==='polar'){g.font='bold 22px system-ui,Arial';g.textAlign='center';g.fillStyle=A1;g.fillText('\u03b4+',x1,y-r1-20);g.fillStyle=A2;g.fillText('\u03b4\u2212',x2,y-r2-20);}
    note(D.type==='polar'?'Shared electrons spend more time near '+D.hi+', so partial charges appear.':'Electrons are shared evenly: no charges.');
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

JS_TUG = r"""
var cv=document.getElementById('c'),g=cv.getContext('2d'),W=cv.width,H=cv.height,t0=null;
var A1='#3B82F6',A2='#F97316',TAU=6.2832;
function ease(x){return x<0?0:(x>1?1:x*x*(3-2*x));}
function atom(x,y,r,col,sym){g.beginPath();g.arc(x,y,r,0,TAU);g.fillStyle=col;g.fill();
  g.fillStyle='#FFFFFF';g.font='bold 24px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(sym,x,y);}
function arrow(x,y,len,dir,col){g.strokeStyle=col;g.fillStyle=col;g.lineWidth=5;g.beginPath();g.moveTo(x,y);g.lineTo(x+dir*len,y);g.stroke();
  g.beginPath();g.moveTo(x+dir*(len+12),y);g.lineTo(x+dir*len,y-9);g.lineTo(x+dir*len,y+9);g.closePath();g.fill();}
function frame(ts){
  if(t0===null)t0=ts; var t=((ts-t0)/1000)%8; g.clearRect(0,0,W,H);
  var y=120,x1=90,x2=630,r=42,mid=(x1+x2)/2,half=(x2-x1)/2-r-6;
  var off=Math.min(1,D.den/2.0)*half;
  var k=ease(t/1.2)*off+Math.sin(t*9)*Math.exp(-t*1.1)*18;
  var kx=mid+k;
  g.strokeStyle='#A16207';g.lineWidth=6;g.beginPath();g.moveTo(x1+r,y);g.lineTo(x2-r,y);g.stroke();
  g.setLineDash([4,6]);g.strokeStyle=D.text;g.globalAlpha=0.45;g.lineWidth=1.5;g.beginPath();g.moveTo(mid,y-52);g.lineTo(mid,y+52);g.stroke();g.setLineDash([]);g.globalAlpha=1;
  g.fillStyle=D.text;g.font='13px system-ui,Arial';g.textAlign='center';g.fillText('middle',mid,y+68);
  atom(x1,y,r,A1,D.lo);atom(x2,y,r,A2,D.hi);
  g.beginPath();g.arc(kx,y,11,0,TAU);g.fillStyle='#DC2626';g.fill();g.lineWidth=2;g.strokeStyle='#fff';g.stroke();
  arrow(x1+8,y-62,D.en1*20,-1,A1);arrow(x2-8,y-62,D.en2*20,1,A2);
  g.fillStyle=D.text;g.font='bold 15px system-ui,Arial';g.textAlign='center';
  g.fillText('pull (EN) = '+D.en1.toFixed(2),x1,y+r+26);g.fillText('pull (EN) = '+D.en2.toFixed(2),x2,y+r+26);
  g.font='16px system-ui,Arial';
  g.fillText('\u0394EN = '+D.den.toFixed(2)+(D.den<0.05?'  (a perfect tie: the knot stays in the middle)':'  (the knot moves toward '+D.hi+')'),W/2,H-18);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

JS_TREE = r"""
var N=D.nodes,P=D.path,W=720,H=330,slot=0,pos={};
function leaves(i){return N[i].leaf?1:leaves(N[i].l)+leaves(N[i].r);}
var L=leaves(0);
function lay(i,d){var n=N[i];if(n.leaf){pos[i]={x:(slot+0.5)*W/L,y:48+d*100};slot++;return pos[i].x;}
  var a=lay(n.l,d+1),b=lay(n.r,d+1);pos[i]={x:(a+b)/2,y:48+d*100};return pos[i].x;}
lay(0,0);
var COL={nonpolar:'#047857',polar:'#1D4ED8',ionic:'#C2410C'};
function draw(step){
  var on={},e={},sv='';for(var s=0;s<=step&&s<P.length;s++){on[P[s]]=1;if(s>0)e[P[s-1]+'>'+P[s]]=1;}
  var o='<svg viewBox="0 0 '+W+' '+H+'" width="100%" style="max-width:720px">';
  for(var i=0;i<N.length;i++){var n=N[i];if(n.leaf)continue;
    [[n.l,n.yes_right?'no':'yes'],[n.r,n.yes_right?'yes':'no']].forEach(function(c){var a=pos[i],b=pos[c[0]],hot=e[i+'>'+c[0]];
      o+='<line x1="'+a.x+'" y1="'+(a.y+22)+'" x2="'+b.x+'" y2="'+(b.y-22)+'" stroke="'+(hot?D.primary:D.text)+'" stroke-width="'+(hot?5:1.5)+'" opacity="'+(hot?1:0.35)+'"/>';
      o+='<text x="'+((a.x+b.x)/2+(b.x<a.x?-14:14))+'" y="'+((a.y+b.y)/2)+'" font-size="13" fill="'+D.text+'" text-anchor="middle">'+c[1]+'</text>';});}
  for(var i=0;i<N.length;i++){var n=N[i],q=pos[i],hot=on[i];
    if(n.leaf){var col=COL[n.cls]||D.primary;
      o+='<rect x="'+(q.x-62)+'" y="'+(q.y-22)+'" width="124" height="44" rx="12" fill="'+(hot?col:D.box)+'" stroke="'+col+'" stroke-width="'+(hot?4:2)+'"/>';
      o+='<text x="'+q.x+'" y="'+(q.y+5)+'" font-size="15" font-weight="700" text-anchor="middle" fill="'+(hot?'#fff':col)+'">'+n.cls+'</text>';}
    else{o+='<rect x="'+(q.x-116)+'" y="'+(q.y-22)+'" width="232" height="44" rx="12" fill="'+(hot?D.primary:D.box)+'" stroke="'+D.primary+'" stroke-width="'+(hot?4:2)+'"/>';
      o+='<text x="'+q.x+'" y="'+(q.y+5)+'" font-size="12" font-weight="700" text-anchor="middle" fill="'+(hot?D.btn:D.text)+'">'+'Electronegativity difference '+(n.op||'>')+' '+n.t+' ?'+'</text>';
      if(hot&&D.vals[i]!==undefined){o+='<text x="'+q.x+'" y="'+(q.y+42)+'" font-size="13" text-anchor="middle" fill="'+D.primary+'" stroke="'+D.box+'" stroke-width="6" paint-order="stroke" font-weight="700">your pair: '+D.vals[i]+'</text>';}}}
  o+='</svg>';document.getElementById('t').innerHTML=o;
  var fin=step>=P.length-1;document.getElementById('m').innerHTML=fin?'Answer: <b style="color:'+(COL[N[P[P.length-1]].cls]||D.primary)+'">'+N[P[P.length-1]].cls+'</b>':'Asking question '+(step+1)+' of '+(P.length-1)+'...';}
var st=0;draw(0);
setInterval(function(){st++;if(st>P.length+2)st=0;draw(Math.min(st,P.length-1));},1100);
"""

JS_MODEL_TREE = r"""
var N=D.nodes,P=D.path,W=720,H=330,slot=0,pos={};
function leaves(i){return N[i].leaf?1:leaves(N[i].l)+leaves(N[i].r);}
var L=leaves(0);
function lay(i,d){var n=N[i];if(n.leaf){pos[i]={x:(slot+0.5)*W/L,y:48+d*100};slot++;return pos[i].x;}
  var a=lay(n.l,d+1),b=lay(n.r,d+1);pos[i]={x:(a+b)/2,y:48+d*100};return pos[i].x;}
lay(0,0);
var COL={nonpolar:'#047857',polar:'#1D4ED8',ionic:'#C2410C'};
function draw(step){
  var on={},e={},sv='';for(var s=0;s<=step&&s<P.length;s++){on[P[s]]=1;if(s>0)e[P[s-1]+'>'+P[s]]=1;}
  var o='<svg viewBox="0 0 '+W+' '+H+'" width="100%" style="max-width:720px">';
  for(var i=0;i<N.length;i++){var n=N[i];if(n.leaf)continue;
    var mq=n.f==='metal (lower)';[[n.l,mq?'no':'yes'],[n.r,mq?'yes':'no']].forEach(function(c){var a=pos[i],b=pos[c[0]],hot=e[i+'>'+c[0]];
      o+='<line x1="'+a.x+'" y1="'+(a.y+22)+'" x2="'+b.x+'" y2="'+(b.y-22)+'" stroke="'+(hot?D.primary:D.text)+'" stroke-width="'+(hot?5:1.5)+'" opacity="'+(hot?1:0.35)+'"/>';
      o+='<text x="'+((a.x+b.x)/2+(b.x<a.x?-14:14))+'" y="'+((a.y+b.y)/2)+'" font-size="13" fill="'+D.text+'" text-anchor="middle">'+c[1]+'</text>';});}
  for(var i=0;i<N.length;i++){var n=N[i],q=pos[i],hot=on[i];
    if(n.leaf){var col=COL[n.cls]||D.primary;
      o+='<rect x="'+(q.x-62)+'" y="'+(q.y-22)+'" width="124" height="44" rx="12" fill="'+(hot?col:D.box)+'" stroke="'+col+'" stroke-width="'+(hot?4:2)+'"/>';
      o+='<text x="'+q.x+'" y="'+(q.y+5)+'" font-size="15" font-weight="700" text-anchor="middle" fill="'+(hot?'#fff':col)+'">'+n.cls+'</text>';}
    else{o+='<rect x="'+(q.x-116)+'" y="'+(q.y-22)+'" width="232" height="44" rx="12" fill="'+(hot?D.primary:D.box)+'" stroke="'+D.primary+'" stroke-width="'+(hot?4:2)+'"/>';
      o+='<text x="'+q.x+'" y="'+(q.y+5)+'" font-size="14" font-weight="700" text-anchor="middle" fill="'+(hot?D.btn:D.text)+'">'+(n.f==='metal (lower)'?'Is the lower-EN atom a metal?':n.f+' \u2264 '+n.t+' ?')+'</text>';
      if(hot&&D.vals[i]!==undefined){o+='<text x="'+q.x+'" y="'+(q.y+42)+'" font-size="13" text-anchor="middle" fill="'+D.primary+'" font-weight="700">your pair: '+(n.f==='metal (lower)'?(D.vals[i]==1?'a metal':'not a metal'):D.vals[i])+'</text>';}}}
  o+='</svg>';document.getElementById('t').innerHTML=o;
  var fin=step>=P.length-1;document.getElementById('m').innerHTML=fin?'Answer: <b style="color:'+(COL[N[P[P.length-1]].cls]||D.primary)+'">'+N[P[P.length-1]].cls+'</b>':'Asking question '+(step+1)+' of '+(P.length-1)+'...';}
var st=0;draw(0);
setInterval(function(){st++;if(st>P.length+2)st=0;draw(Math.min(st,P.length-1));},1100);
"""

JS_LATTICE = r"""
var cv=document.getElementById('c'),g=cv.getContext('2d'),W=cv.width,H=cv.height,TAU=6.2832;
var n=4,pts=[],i,j,k;
for(i=0;i<n;i++)for(j=0;j<n;j++)for(k=0;k<n;k++)pts.push({x:i-1.5,y:j-1.5,z:k-1.5,cat:((i+j+k)%2===0),ix:[i,j,k]});
var ay=0.6,ax=-0.45,drag=false,lx=0,ly=0,auto=true,tPrev=null;
cv.addEventListener('pointerdown',function(e){drag=true;auto=false;lx=e.clientX;ly=e.clientY;});
window.addEventListener('pointerup',function(){drag=false;});
window.addEventListener('pointermove',function(e){if(!drag)return;ay+=(e.clientX-lx)*0.01;ax+=(e.clientY-ly)*0.01;lx=e.clientX;ly=e.clientY;});
function proj(p){var x=p.x*Math.cos(ay)+p.z*Math.sin(ay),z=-p.x*Math.sin(ay)+p.z*Math.cos(ay);
  var y=p.y*Math.cos(ax)-z*Math.sin(ax);z=p.y*Math.sin(ax)+z*Math.cos(ax);
  var s=9/(9-z*1.0);return {X:W/2+x*62*s,Y:H/2+y*62*s,Z:z,S:s};}
function frame(ts){
  if(tPrev===null)tPrev=ts;var dt=(ts-tPrev)/1000;tPrev=ts;if(auto)ay+=dt*0.5;
  g.clearRect(0,0,W,H);var q=pts.map(function(p){var r=proj(p);r.cat=p.cat;r.ix=p.ix;return r;});
  g.lineWidth=1.2;g.strokeStyle=D.text;g.globalAlpha=0.25;
  for(var a=0;a<q.length;a++)for(var b=a+1;b<q.length;b++){var d=Math.abs(q[a].ix[0]-q[b].ix[0])+Math.abs(q[a].ix[1]-q[b].ix[1])+Math.abs(q[a].ix[2]-q[b].ix[2]);
    if(d===1){g.beginPath();g.moveTo(q[a].X,q[a].Y);g.lineTo(q[b].X,q[b].Y);g.stroke();}}
  g.globalAlpha=1;
  q.sort(function(u,v){return u.Z-v.Z;});
  q.forEach(function(p){var r=(p.cat?15:22)*p.S,col=p.cat?'#3B82F6':'#F97316';
    var gr=g.createRadialGradient(p.X-r*0.35,p.Y-r*0.35,r*0.1,p.X,p.Y,r);gr.addColorStop(0,'rgba(255,255,255,0.8)');gr.addColorStop(0.35,col);gr.addColorStop(1,col);
    g.beginPath();g.arc(p.X,p.Y,r,0,TAU);g.fillStyle=gr;g.fill();});
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

def _w_electrons(lo, hi, ml, den):
    data = {"lo": lo, "hi": hi, "type": ml, "den": den, "text": col["text"]}
    inner = '<canvas id="c" width="720" height="300" style="width:100%;max-width:720px;height:auto"></canvas>'
    return _page(inner, JS_ELECTRONS, data, col["text"])

def _w_tug(lo, hi, den):
    data = {"lo": lo, "hi": hi, "den": den, "en1": ELEMENTS[lo][1], "en2": ELEMENTS[hi][1], "text": col["text"]}
    inner = '<canvas id="c" width="720" height="240" style="width:100%;max-width:720px;height:auto"></canvas>'
    return _page(inner, JS_TUG, data, col["text"])

def _w_tree(f):
    # Animation only: a simple delta-EN rule. The trained model is not used or changed here.
    den = round(float(f[2]), 2)
    nodes = [{"leaf": False, "f": "ΔEN", "t": 1.7, "l": 2, "r": 1, "yes_right": True},
             {"leaf": True, "cls": "ionic"},
             {"leaf": False, "f": "ΔEN", "t": 0.5, "op": "\u2265", "l": 3, "r": 4},
             {"leaf": True, "cls": "polar"},
             {"leaf": True, "cls": "nonpolar"}]
    path = [0, 1] if den > 1.7 else ([0, 2, 3] if den >= 0.5 else [0, 2, 4])
    vals = {i: den for i in path if not nodes[i]["leaf"]}
    data = {"nodes": nodes, "path": path, "vals": vals, "text": col["text"],
            "box": col["box"], "primary": col["primary"], "btn": _button_text(col["primary"])}
    inner = ('<div id="t"></div><div id="m" style="text-align:center;font-size:16px;margin-top:4px"></div>')
    return _page(inner, JS_TREE, data, col["text"])

def _w_model_tree(f):
    tr = model.tree_
    nodes = []
    for i in range(tr.node_count):
        if tr.children_left[i] == -1:
            nodes.append({"leaf": True, "cls": str(model.classes_[tr.value[i][0].argmax()])})
        else:
            nodes.append({"leaf": False, "f": FEATURE_LABELS[int(tr.feature[i])],
                          "t": round(float(tr.threshold[i]), 3),
                          "l": int(tr.children_left[i]), "r": int(tr.children_right[i])})
    path = model.decision_path(pd.DataFrame([f], columns=FEATURES)).indices.tolist()
    vals = {i: round(float(f[int(tr.feature[i])]), 2) for i in path if not nodes[i]["leaf"]}
    data = {"nodes": nodes, "path": [int(i) for i in path], "vals": vals, "text": col["text"],
            "box": col["box"], "primary": col["primary"], "btn": _button_text(col["primary"])}
    inner = ('<div id="t"></div><div id="m" style="text-align:center;font-size:16px;margin-top:4px"></div>')
    return _page(inner, JS_MODEL_TREE, data, col["text"])

def _w_lattice():
    data = {"text": col["text"]}
    inner = ('<canvas id="c" width="720" height="360" style="width:100%;max-width:720px;height:auto;cursor:grab;touch-action:none"></canvas>'
             '<div style="text-align:center;font-size:14px;margin-top:4px">'
             '<span style="color:#3B82F6;font-weight:700">&#9679; Na&#8314;</span> (small) &nbsp;&nbsp; '
             '<span style="color:#F97316;font-weight:700">&#11044; Cl&#8315;</span> (bigger) &nbsp;&nbsp; drag to rotate</div>')
    return _page(inner, JS_LATTICE, data, col["text"])

def _show(html, height):
    try:
        components.html(html, height=height)
    except Exception as err:
        st.warning("This animation could not be shown here: " + str(err))

def show_animations(a, b, ml, f):
    lo, hi = _ordered(a, b)
    den = f[2]
    st.subheader("See it happen")
    t1, t2, t3, t4 = st.tabs(["⚡ Electrons", "🪢 Tug of war", "🌳 Simple Decision Tree", "🧊 NaCl crystal (3D)"])
    with t1:
        if ml == "ionic":
            st.markdown(f"**What you are seeing:** {lo} pulls on electrons far less than {hi}. {hi} wins the tug-of-war completely, so an electron moves over. {lo} becomes a positive ion and {hi} a negative ion. The opposite charges attract, and that attraction is the **ionic bond**.")
        elif ml == "polar":
            st.markdown(f"**What you are seeing:** {hi} pulls harder than {lo}, so the shared electron cloud sits closer to {hi}. {hi} gets a partial negative charge (δ−) and {lo} a partial positive charge (δ+). No electron fully leaves, so the bond is **polar covalent**.")
        else:
            st.markdown(f"**What you are seeing:** {lo} and {hi} pull on the shared electrons about equally, so the electron cloud stays in the middle. No charges appear: a **nonpolar covalent** bond.")
        _show(_w_electrons(lo, hi, ml, den), 330)
    with t2:
        st.markdown(f"**What you are seeing:** electronegativity (EN) is how hard an atom pulls shared electrons, like a player in a tug-of-war. Each arrow is one atom's pull, and the red knot moves toward the stronger atom. The bigger the difference ΔEN = {den:.2f}, the further the knot moves. The common cut-offs are 0.4 and 1.7, but they are conventions, not physical laws.")
        _show(_w_tug(lo, hi, den), 270)
    with t3:
        st.markdown("**What you are seeing:** a simple ΔEN rule. Above 1.7 is ionic; otherwise the bond is covalent, polar from 0.5 and nonpolar below 0.5. The prediction above comes from the trained model, so the two can differ.")
        _show(_w_tree(f), 400)
    with t4:
        if ml != "ionic":
            st.caption("Your pair is not ionic, so this tab shows NaCl, the standard ionic example.")
        st.markdown("**What you are seeing:** ionic compounds are not single pairs of atoms. The ions pack into a repeating 3D lattice where every Na⁺ is surrounded by six Cl⁻ and every Cl⁻ by six Na⁺. Cl⁻ is drawn bigger because it is a bigger ion. Other ionic compounds can have different ratios (for example MgCl₂).")
        _show(_w_lattice(), 410)
    with st.expander("🌳 Decision tree", expanded=False):
        st.markdown("**What you are seeing:** this is the real tree the model learned from the 70 examples. Your pair travels down it one yes/no question at a time, and the box where it stops is the prediction. The numbers under the boxes are your pair's values. The first question is only about metals: if the lower-EN atom is a metal, the answer is ionic straight away. If not, the tree checks ΔEN to choose between nonpolar and polar.")
        _show(_w_model_tree(f), 400)


st.set_page_config(page_title="Bond Predictor", page_icon="⚛️", initial_sidebar_state="expanded")

# ---- THEMES: pick one from the sidebar, or choose "Custom" to set every color yourself ----
THEMES = {
    "Ocean":    {"primary": "#0B8484", "bg": "#EEF2F8", "box": "#FFFFFF", "text": "#1E293B"},
    "Midnight": {"primary": "#2DD4BF", "bg": "#0E1626", "box": "#16233A", "text": "#E5ECF6"},
    "Sunset":   {"primary": "#C2410C", "bg": "#FFF4EA", "box": "#FFFFFF", "text": "#3B1F14"},
    "Violet":   {"primary": "#6D28D9", "bg": "#F3EFFA", "box": "#FFFFFF", "text": "#231942"},
}

def _lum(h):
    r, g, bl = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(bl)

def _button_text(primary):
    # white or near-black, whichever is easier to read on the button color
    l = _lum(primary)
    return "#FFFFFF" if 1.05 / (l + 0.05) >= (l + 0.05) / (_lum("#0B1220") + 0.05) else "#0B1220"

with st.sidebar:
    st.header("Theme")
    choice = st.radio("Choose a theme", list(THEMES) + ["Custom"])
    if choice == "Custom":
        base = THEMES["Ocean"]
        col = {
            "primary": st.color_picker("Button color", base["primary"]),
            "bg": st.color_picker("Page background", base["bg"]),
            "box": st.color_picker("Boxes and menus", base["box"]),
            "text": st.color_picker("Text color", base["text"]),
        }
    else:
        col = THEMES[choice]

_css = """
.stApp {background-color: @BG@;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li, .stApp span,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stHeading"] {color: @TEXT@;}
button[data-testid="stBaseButton-primary"] {background-color: @PRIMARY@; border-color: @PRIMARY@;}
button[data-testid="stBaseButton-primary"] p {color: @BTNTEXT@;}
div[data-baseweb="select"] > div {background-color: @BOX@;}
div[data-baseweb="select"] * {color: @TEXT@;}
div[data-baseweb="popover"] ul {background-color: @BOX@;}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * {color: @TEXT@;}
section[data-testid="stSidebar"] {background-color: @BOX@;}
[data-testid="stMetric"], [data-testid="stExpander"] {background-color: @BOX@; padding: 8px; border-radius: 10px;}
"""
for _k, _v in (("@BTNTEXT@", _button_text(col["primary"])), ("@PRIMARY@", col["primary"]),
               ("@BG@", col["bg"]), ("@BOX@", col["box"]), ("@TEXT@", col["text"])):
    _css = _css.replace(_k, _v)
st.markdown("<style>" + _css + "</style>", unsafe_allow_html=True)
st.title("Predict a chemical bond")
st.caption("Choose two elements to estimate the bond type using electronegativity and a Decision Tree model.")

names = [f"{k} – {v[0]}" for k, v in ELEMENTS.items()]
symbols = list(ELEMENTS.keys())
c1, c2 = st.columns(2)
a = symbols[names.index(c1.selectbox("Element 1", names, index=symbols.index("Na")))]
b = symbols[names.index(c2.selectbox("Element 2", names, index=symbols.index("Cl")))]
for _column, sym in ((c1, a), (c2, b)):
    _column.write(f"Pauling EN: **{en_text(sym)}**")
    if sym in NOTES:
        _column.caption(NOTES[sym])

if st.button("PREDICT BOND →", type="primary"):
    missing = [s for s in (a, b) if ELEMENTS[s][1] is None]
    if missing:
        st.warning("No Pauling electronegativity is available for " + ", ".join(missing)
                   + ", so a bond type cannot be predicted for this pair.")
    else:
        f = features(a, b)
        ml = model.predict(pd.DataFrame([f], columns=FEATURES))[0]
        rule = simple_rule(f[2])

        st.subheader("Prediction result")
        st.markdown(f"**ΔEN = |{ELEMENTS[a][1]:.2f} − {ELEMENTS[b][1]:.2f}| = {f[2]:.2f}**")
        st.success(f"{a} – {b}:  **{LABELS[ml]}**")
        st.write(EXPLAIN[ml])

        k1, k2 = st.columns(2)
        k1.metric("Simple ΔEN rule", LABELS[rule])
        k2.metric("Decision Tree model", LABELS[ml])
        if rule != ml:
            st.info("The model and the simple rule disagree. The model also checks whether a metal is involved, not only the ΔEN.")
        if ELEMENTS[a][2] == 1 and ELEMENTS[b][2] == 1:
            st.warning("Both elements are metals. Their real bond is metallic, which this model was never taught (only nonpolar, polar and ionic), so treat this result with caution.")

        show_animations(a, b, ml, f)

        with st.expander("How the tree decided"):
            fig, ax = plt.subplots(figsize=(10, 5))
            plot_tree(model, feature_names=FEATURES, class_names=list(model.classes_),
                      filled=True, rounded=True, fontsize=8, ax=ax)
            st.pyplot(fig)

st.caption("Trained on 70 labelled bonds. Model: scikit-learn DecisionTreeClassifier.")
