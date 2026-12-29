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

JS_COMMON = r"""
var cv=document.getElementById('c'),g=cv.getContext('2d'),TAU=6.2832,A1='#3B82F6',A2='#F97316',t0=null;
var W=+cv.getAttribute('width'),H=+cv.getAttribute('height'),dpr=window.devicePixelRatio||1;
cv.width=W*dpr;cv.height=H*dpr;g.scale(dpr,dpr);
function ease(x){return x<0?0:(x>1?1:x*x*(3-2*x));}
function lerp(a,b,u){return a+(b-a)*u;}
function rr(x,y,w,h,r){g.beginPath();g.moveTo(x+r,y);g.arcTo(x+w,y,x+w,y+h,r);g.arcTo(x+w,y+h,x,y+h,r);g.arcTo(x,y+h,x,y,r);g.arcTo(x,y,x+w,y,r);g.closePath();}
function atom(x,y,r,col,sym,glow){
  g.save();if(glow){g.shadowColor=col;g.shadowBlur=glow;}
  var gr=g.createRadialGradient(x-r*0.35,y-r*0.35,r*0.1,x,y,r);
  gr.addColorStop(0,'rgba(255,255,255,0.6)');gr.addColorStop(0.4,col);gr.addColorStop(1,col);
  g.beginPath();g.arc(x,y,r,0,TAU);g.fillStyle=gr;g.fill();g.restore();
  g.fillStyle='#FFFFFF';g.font='bold '+Math.round(r*0.58)+'px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(sym,x,y+1);
}
function electron(x,y,s){s=s||1;g.save();g.shadowColor='#FACC15';g.shadowBlur=14;g.beginPath();g.arc(x,y,7*s,0,TAU);g.fillStyle='#FDE047';g.fill();g.restore();
  g.lineWidth=1.5;g.strokeStyle='#B45309';g.beginPath();g.arc(x,y,7*s,0,TAU);g.stroke();}
function ring(x,y,r){g.beginPath();g.arc(x,y,r,0,TAU);g.strokeStyle=D.text;g.globalAlpha=0.25;g.lineWidth=1.5;g.setLineDash([4,5]);g.stroke();g.setLineDash([]);g.globalAlpha=1;}
function steps(cur,labels){for(var k=0;k<labels.length;k++){var cx=30+k*232,on=k<=cur;
  g.beginPath();g.arc(cx,26,13,0,TAU);g.fillStyle=on?D.primary:'rgba(128,128,128,0.3)';g.fill();
  g.fillStyle=on?D.btn:D.text;g.font='bold 14px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(k+1,cx,27);
  g.fillStyle=D.text;g.globalAlpha=on?1:0.5;g.font=(k===cur?'bold ':'')+'15px system-ui,Arial';g.textAlign='left';g.fillText(labels[k],cx+20,27);g.globalAlpha=1;}}
function note(txt){g.font='15px system-ui,Arial';var w=Math.min(W-16,g.measureText(txt).width+34);
  rr((W-w)/2,H-46,w,32,16);g.fillStyle=D.box;g.fill();g.lineWidth=1.5;g.strokeStyle=D.primary;g.stroke();
  g.fillStyle=D.text;g.textAlign='center';g.textBaseline='middle';g.fillText(txt,W/2,H-30);}
function arrow(x,y,len,dir,col,w){w=w||5;g.strokeStyle=col;g.fillStyle=col;g.lineWidth=w;g.lineCap='round';g.beginPath();g.moveTo(x,y);g.lineTo(x+dir*len,y);g.stroke();
  g.beginPath();g.moveTo(x+dir*(len+13),y);g.lineTo(x+dir*len,y-9);g.lineTo(x+dir*len,y+9);g.closePath();g.fill();}
"""

JS_ELECTRONS = r"""
var x1=190,x2=530,y=150,r1=44,r2=48,SLOTS=[-1.9,-1.15,-0.4,0.35,1.1,1.85];
function lab(x,yy,txt,c){g.fillStyle=c;g.font='bold 14px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText(txt,x,yy);}
function pulls(X1,X2,al){g.globalAlpha=al;var wob=1+0.07*Math.sin(Date.now()/140);
  arrow(X1+8,y-98,D.en1*20,-1,A1,2+D.en1*1.2);arrow(X2-8,y-98,D.en2*20*wob,1,A2,2+D.en2*1.2);g.globalAlpha=1;}
function ionic(p){
  var conv=ease((p-6.4)/1.3),close=conv*30,X1=x1+close,X2=x2-close,R1=lerp(r1,r1*0.8,conv),R2=lerp(r2,r2*1.1,conv);
  steps(p<3?0:(p<6.4?1:2),['Neutral atoms','Electron transfer','Ionic bond']);
  ring(X1,y,R1+20);ring(X2,y,R2+20);
  pulls(X1,X2,(1-conv)*ease(p/1.2));
  atom(X1,y,R1,A1,D.lo,conv*20);atom(X2,y,R2,A2,D.hi,conv*20+(p>2.5&&p<6.4?14:0));
  if(conv<0.5){lab(X1,y+R1+18,'EN '+D.en1.toFixed(2)+' (weak pull)',A1);lab(X2,y+R2+18,'EN '+D.en2.toFixed(2)+' (strong pull)',A2);}
  else{g.globalAlpha=ease((conv-0.5)*2);lab(X1,y+R1+18,'cation (oxidized)',A1);lab(X2,y+R2+18,'anion (reduced)',A2);g.globalAlpha=1;}
  for(var k=0;k<SLOTS.length;k++){var a=SLOTS[k];g.globalAlpha=0.55;electron(X2+(R2+20)*Math.cos(a),y+(R2+20)*Math.sin(a),0.7);g.globalAlpha=1;}
  var tx=X2-(R2+20),ex,ey;
  if(p<3){var a=p*3;ex=X1+(R1+20)*Math.cos(a);ey=y+(R1+20)*Math.sin(a);
    g.beginPath();g.arc(tx,y,9+3*Math.sin(p*5),0,TAU);g.setLineDash([3,3]);g.strokeStyle=A2;g.lineWidth=2;g.stroke();g.setLineDash([]);}
  else if(p<5.4){var u=ease((p-3)/2.4),a0=9,sx=x1+(r1+20)*Math.cos(a0),sy=y+(r1+20)*Math.sin(a0),cy=y-110;
    function B(v){var w=1-v;return [w*w*sx+2*w*v*((sx+tx)/2)+v*v*tx,w*w*sy+2*w*v*cy+v*v*y];}
    var q=B(u);ex=q[0];ey=q[1];
    for(var j=8;j>=1;j--){var qq=B(Math.max(0,u-j*0.04));g.globalAlpha=0.07*(9-j);electron(qq[0],qq[1],0.55);}g.globalAlpha=1;}
  else{ex=tx;ey=y;}
  electron(ex,ey);
  if(conv>0){g.globalAlpha=conv;g.font='bold 20px system-ui,Arial';g.textAlign='center';
    g.beginPath();g.arc(X1+R1*0.75,y-R1*0.75,14,0,TAU);g.fillStyle='#FFFFFF';g.fill();g.lineWidth=2.5;g.strokeStyle=A1;g.stroke();g.fillStyle=A1;g.fillText('+',X1+R1*0.75,y-R1*0.75+1);
    g.beginPath();g.arc(X2+R2*0.75,y-R2*0.75,14,0,TAU);g.fillStyle='#FFFFFF';g.fill();g.lineWidth=2.5;g.strokeStyle=A2;g.stroke();g.fillStyle=A2;g.fillText('\u2212',X2+R2*0.75,y-R2*0.75+1);
    var m=(X1+R1+X2-R2)/2,gap=(X2-R2-20)-(X1+R1+20);
    if(gap>8){arrow(m-gap/2+4,y+R2+44,Math.max(2,gap/2-18),1,D.primary,4);arrow(m+gap/2-4,y+R2+44,Math.max(2,gap/2-18),-1,D.primary,4);}
    if(p>7.7){var s=(p*1.6)%1;g.globalAlpha=(1-s)*0.8;g.beginPath();g.arc(m,y,6+s*34,0,TAU);g.strokeStyle=D.primary;g.lineWidth=3;g.stroke();}
    g.globalAlpha=1;}
  note(p<3?'\u0394EN = '+D.den.toFixed(2)+': '+D.lo+' tends to lose an electron, '+D.hi+' tends to gain one.':(p<6.4?D.hi+' has the higher EN, so it attracts the valence electron: electron transfer.':'Cation + anion: electrostatic attraction forms the ionic bond.'));
}
function covalent(p){
  var pol=D.type==='polar',ap=ease(p/2),X1=x1-90*(1-ap),X2=x2+90*(1-ap);
  var cloud=ease((p-2)/1.2),pull=pol?ease((p-4.2)/1.6):0,k=Math.min(1,D.den/1.5),shift=pull*k*95,cx=(X1+X2)/2+shift;
  steps(p<2?0:(p<4.2?1:2),['Atoms approach','Electron sharing',pol?'Unequal sharing':'Equal sharing']);
  pulls(X1,X2,ap);
  if(cloud>0){g.save();g.translate(cx,y);g.scale(2.1,0.85);var cg=g.createRadialGradient(0,0,5,0,0,115);
    cg.addColorStop(0,'rgba(250,204,21,'+(0.55*cloud)+')');cg.addColorStop(1,'rgba(250,204,21,0)');g.fillStyle=cg;g.beginPath();g.arc(0,0,115,0,TAU);g.fill();g.restore();
    if(pull>0){g.save();g.translate(X2-24,y);g.scale(1.3,1);var dg=g.createRadialGradient(0,0,4,0,0,70);
      dg.addColorStop(0,'rgba(249,115,22,'+(0.55*pull*k)+')');dg.addColorStop(1,'rgba(249,115,22,0)');g.fillStyle=dg;g.beginPath();g.arc(0,0,70,0,TAU);g.fill();g.restore();}}
  atom(X1,y,r1,A1,D.lo,0);atom(X2,y,r2,A2,D.hi,pull*k*22);
  lab(X1,y+r1+18,'EN '+D.en1.toFixed(2),A1);lab(X2,y+r2+18,'EN '+D.en2.toFixed(2),A2);
  if(cloud>0){var b=pol?Math.min(0.92,0.3+k*0.65)*pull:0;
    for(var j=0;j<2;j++){var ph=p*2.4+j*Math.PI,th=ph-b*Math.sin(ph);g.globalAlpha=cloud;electron(cx+215*Math.cos(th),y+72*Math.sin(th));}g.globalAlpha=1;}
  if(pol&&pull>0.5){var al=ease((pull-0.5)*2);g.globalAlpha=al;g.font='bold 26px system-ui,Arial';g.textAlign='center';
    g.fillStyle=A1;g.fillText('\u03b4+',X1,y-r1-22);g.fillStyle=A2;g.fillText('\u03b4\u2212',X2,y-r2-22);
    g.fillStyle=D.text;g.font='13px system-ui,Arial';g.fillText('dipole moment (\u03bc)',(X1+X2)/2,y+r2+40);
    arrow(X1+20,y+r2+54,(X2-X1-40)*0.8,1,D.primary,4);g.globalAlpha=1;}
  note(p<2?'Two atoms approach: their valence orbitals begin to overlap.':(p<4.2?'Valence electrons are shared: a covalent bond forms.':(pol?'Higher EN on '+D.hi+': electron density shifts toward it \u2192 \u03b4\u2212/\u03b4+, a dipole.':'\u0394EN \u2248 0: equal sharing, even electron density, no dipole.')));
}
function frame(ts){
  if(t0===null)t0=ts;var t=(ts-t0)/1000;g.clearRect(0,0,W,H);
  if(D.type==='ionic')ionic(t%12);else covalent(t%11);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

JS_TUG = r"""
function frame(ts){
  if(t0===null)t0=ts;var t=((ts-t0)/1000)%9;g.clearRect(0,0,W,H);
  var y=120,x1=90,x2=630,r=42,mid=(x1+x2)/2,half=(x2-x1)/2-r-6,off=Math.min(1,D.den/2.0)*half;
  var k=ease((t-0.6)/1.4)*off+(t>2?Math.sin((t-2)*10)*Math.exp(-(t-2)*1.3)*10:0),kx=mid+k;
  var sh=(t>0.4&&t<2.2)?Math.sin(t*45)*1.6:0,g1=ease(t/0.8);
  g.lineCap='round';g.strokeStyle='#92400E';g.lineWidth=9;g.beginPath();g.moveTo(x1+r,y);g.lineTo(x2-r,y);g.stroke();
  g.strokeStyle='#D6A354';g.lineWidth=9;g.setLineDash([5,9]);g.beginPath();g.moveTo(x1+r,y);g.lineTo(x2-r,y);g.stroke();g.setLineDash([]);
  g.setLineDash([4,6]);g.strokeStyle=D.text;g.globalAlpha=0.4;g.lineWidth=1.5;g.beginPath();g.moveTo(mid,y-58);g.lineTo(mid,y+58);g.stroke();g.setLineDash([]);g.globalAlpha=1;
  g.fillStyle=D.text;g.font='13px system-ui,Arial';g.textAlign='center';g.fillText('middle',mid,y+74);
  atom(x1+sh,y,r,A1,D.lo,t>2.2?0:10);atom(x2+sh,y,r,A2,D.hi,t>2.2?0:10);
  g.save();g.shadowColor='#DC2626';g.shadowBlur=16;g.beginPath();g.arc(kx,y,12,0,TAU);g.fillStyle='#DC2626';g.fill();g.restore();
  g.lineWidth=2.5;g.strokeStyle='#FFFFFF';g.beginPath();g.arc(kx,y,12,0,TAU);g.stroke();
  arrow(x1+8,y-66,D.en1*20*g1,-1,A1,6);arrow(x2-8,y-66,D.en2*20*g1,1,A2,6);
  g.fillStyle=D.text;g.font='bold 15px system-ui,Arial';g.textAlign='center';
  g.fillText('pull (EN) = '+D.en1.toFixed(2),x1,y+r+26);g.fillText('pull (EN) = '+D.en2.toFixed(2),x2,y+r+26);
  note('\u0394EN = '+D.den.toFixed(2)+(D.den<0.05?': a perfect tie, the knot stays in the middle':': the knot moves toward '+D.hi));
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

JS_TREE = r"""
var N=D.nodes,P=D.path,pos={},slot=0,maxd=0;
function leaves(i){return N[i].leaf?1:leaves(N[i].l)+leaves(N[i].r);}
var L=leaves(0),bw=Math.min(190,W/L-14);
function lay(i,d){var n=N[i];if(d>maxd)maxd=d;if(n.leaf){pos[i]={x:(slot+0.5)*W/L,d:d};slot++;return pos[i].x;}
  var a=lay(n.l,d+1),b=lay(n.r,d+1);pos[i]={x:(a+b)/2,d:d};return pos[i].x;}
lay(0,0);
var DY=(H-60-120)/Math.max(1,maxd);for(var i in pos)pos[i].y=64+pos[i].d*DY;
var COL={nonpolar:'#047857',polar:'#1D4ED8',ionic:'#C2410C'},seg=1.7,n=P.length,total=n*seg+3.5;
function drawNode(i,hot,pop,glow){var nd=N[i],q=pos[i],w=nd.leaf?bw*0.8:bw,h=46,col=nd.leaf?(COL[nd.cls]||D.primary):D.primary;
  g.save();g.translate(q.x,q.y);g.scale(pop,pop);if(glow){g.shadowColor=col;g.shadowBlur=glow;}
  rr(-w/2,-h/2,w,h,14);g.fillStyle=hot?col:D.box;g.fill();g.shadowBlur=0;g.lineWidth=hot?3:2;g.strokeStyle=col;g.stroke();
  g.fillStyle=hot?(nd.leaf?'#FFFFFF':D.btn):(nd.leaf?col:D.text);g.font='bold 14px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';
  g.fillText(nd.leaf?(D.labels[nd.cls]||nd.cls):nd.f+' \u2264 '+nd.t+' ?',0,1);g.restore();}
function frame(ts){
  if(t0===null)t0=ts;var t=((ts-t0)/1000)%total;g.clearRect(0,0,W,H);
  var fin=t>=n*seg,idx=fin?n-1:Math.floor(t/seg),loc=fin?seg:t-idx*seg,mv=idx===0?1:ease(loc/0.9),R={},s;
  for(s=0;s<idx;s++)R[P[s]]=1;if(mv>=1)R[P[idx]]=1;
  for(var i=0;i<N.length;i++){var nd=N[i];if(nd.leaf)continue;
    [[nd.l,'yes'],[nd.r,'no']].forEach(function(c){var a=pos[i],b=pos[c[0]],full=R[i]&&R[c[0]],part=(idx>0&&P[idx-1]===i&&P[idx]===c[0]&&mv<1)?mv:0;
      g.lineCap='round';g.strokeStyle=D.text;g.globalAlpha=0.3;g.lineWidth=2;g.beginPath();g.moveTo(a.x,a.y+23);g.lineTo(b.x,b.y-23);g.stroke();g.globalAlpha=1;
      var f=full?1:part;if(f>0){g.strokeStyle=D.primary;g.lineWidth=6;g.beginPath();g.moveTo(a.x,a.y+23);g.lineTo(lerp(a.x,b.x,f),lerp(a.y+23,b.y-23,f));g.stroke();}
      g.fillStyle=(full||part)?D.primary:D.text;g.globalAlpha=(full||part)?1:0.6;g.font='bold 13px system-ui,Arial';g.textAlign='center';
      g.fillText(c[1],(a.x+b.x)/2+(c[1]==='yes'?-18:18),(a.y+b.y)/2);g.globalAlpha=1;});}
  for(var i=0;i<N.length;i++){var pop=1,glow=0;
    if(R[i]&&i===P[idx]&&idx>0&&!fin)pop=1+0.1*Math.sin(Math.min(1,(loc-0.9)/0.4)*Math.PI);
    if(fin&&i===P[n-1])glow=14+10*Math.sin(t*6);
    drawNode(i,!!R[i],pop,glow);
    if(R[i]&&!N[i].leaf&&D.vals[i]!==undefined){g.fillStyle=D.primary;g.font='bold 13px system-ui,Arial';g.textAlign='center';g.fillText('your pair: '+D.vals[i],pos[i].x,pos[i].y+38);}}
  var tp=idx===0?pos[P[0]]:{x:lerp(pos[P[idx-1]].x,pos[P[idx]].x,mv),y:lerp(pos[P[idx-1]].y,pos[P[idx]].y,mv)};
  var ts2=idx===0?ease(t/0.6):1,ty=tp.y-40;g.save();g.translate(tp.x,ty);g.scale(ts2,ts2);g.shadowColor='#FACC15';g.shadowBlur=16;
  g.font='bold 14px system-ui,Arial';var tw=g.measureText(D.pair).width+24;rr(-tw/2,-13,tw,26,13);g.fillStyle='#FDE047';g.fill();g.shadowBlur=0;g.lineWidth=2;g.strokeStyle='#B45309';g.stroke();
  g.fillStyle='#422006';g.textAlign='center';g.textBaseline='middle';g.fillText(D.pair,0,1);g.restore();
  var msg;
  if(fin)msg='Answer: '+(D.labels[N[P[n-1]].cls]||N[P[n-1]].cls);
  else{var cur=(mv<1&&idx>0)?P[idx-1]:P[idx],nd=N[cur];
    if(mv<1&&idx>0){var yes=P[idx]===nd.l;msg='Is '+nd.f+' \u2264 '+nd.t+'?  Your value '+D.vals[cur]+' \u2192 '+(yes?'YES':'NO');}
    else msg='Question '+(idx+1)+': is '+nd.f+' \u2264 '+nd.t+' ?';}
  note(msg);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

JS_RULER = r"""
var XA=50,XB=670,MAXV=3.5,BY=120,BH=48;
function xs(v){return XA+(XB-XA)*Math.min(v,MAXV)/MAXV;}
var Z=[[0,0.4,'#047857','Nonpolar'],[0.4,1.7,'#1D4ED8','Polar'],[1.7,MAXV,'#C2410C','Ionic']];
function zoneCol(v){return v<=0.4?Z[0][2]:(v<1.7?Z[1][2]:Z[2][2]);}
function frame(ts){
  if(t0===null)t0=ts;var t=((ts-t0)/1000)%8;g.clearRect(0,0,W,H);
  for(var i=0;i<3;i++){var z=Z[i],a=xs(z[0]),b=xs(z[1]);
    g.save();rr(XA,BY,XB-XA,BH,14);g.clip();g.fillStyle=z[2];g.globalAlpha=0.9;g.fillRect(a,BY,b-a,BH);g.restore();
    g.fillStyle='#FFFFFF';g.font='bold 15px system-ui,Arial';g.textAlign='center';g.textBaseline='middle';
    if(b-a>60)g.fillText(z[3],(a+b)/2,BY+BH/2);}
  g.fillStyle=D.text;g.font='13px system-ui,Arial';g.textAlign='center';
  [[0,'0'],[0.4,'0.4'],[1.7,'1.7'],[MAXV,'3.5']].forEach(function(q){g.fillText(q[1],xs(q[0]),BY+BH+16);
    g.globalAlpha=0.5;g.fillRect(xs(q[0])-0.75,BY+BH,1.5,6);g.globalAlpha=1;});
  g.fillText('\u0394EN (difference in electronegativity)',(XA+XB)/2,BY+BH+38);
  if(D.thr!==null){var tx=xs(D.thr);g.setLineDash([5,4]);g.strokeStyle=D.text;g.lineWidth=2;g.beginPath();g.moveTo(tx,BY-10);g.lineTo(tx,BY+BH+4);g.stroke();g.setLineDash([]);
    g.fillStyle=D.text;g.font='bold 12px system-ui,Arial';g.textAlign='left';g.fillText('model cut-off '+D.thr.toFixed(2),tx+6,BY-16);}
  var u=ease(t/1.6),v=D.den*u,px=xs(v),bounce=t>1.6?Math.abs(Math.sin((t-1.6)*8))*Math.exp(-(t-1.6)*2.2)*14:0,c=zoneCol(v),py=BY-10-bounce;
  g.save();g.shadowColor=c;g.shadowBlur=14;g.beginPath();g.moveTo(px,BY-2);g.lineTo(px-11,py-14);g.lineTo(px+11,py-14);g.closePath();g.fillStyle=c;g.fill();g.restore();
  g.lineWidth=2.5;g.strokeStyle='#FFFFFF';g.beginPath();g.moveTo(px,BY-2);g.lineTo(px-11,py-14);g.lineTo(px+11,py-14);g.closePath();g.stroke();
  var lb=D.pair+'   \u0394EN = '+v.toFixed(2);g.font='bold 15px system-ui,Arial';var w=g.measureText(lb).width+26,lx=Math.max(w/2+6,Math.min(W-w/2-6,px));
  rr(lx-w/2,py-58,w,30,15);g.fillStyle=D.box;g.fill();g.lineWidth=2;g.strokeStyle=c;g.stroke();
  g.fillStyle=D.text;g.textAlign='center';g.textBaseline='middle';g.fillText(lb,lx,py-43);
  note(D.msg);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
"""

def _data(**kw):
    d = {"text": col["text"], "box": col["box"], "primary": col["primary"], "btn": _button_text(col["primary"])}
    d.update(kw)
    return d

def _canvas(w, h):
    return '<canvas id="c" width="%d" height="%d" style="width:100%%;max-width:%dpx;height:auto"></canvas>' % (w, h, w)

def _w_electrons(lo, hi, ml, den):
    return _page(_canvas(720, 320), JS_COMMON + JS_ELECTRONS, _data(lo=lo, hi=hi, type=ml, den=den, en1=ELEMENTS[lo][1], en2=ELEMENTS[hi][1]), col["text"])

def _w_tug(lo, hi, den):
    return _page(_canvas(720, 250), JS_COMMON + JS_TUG,
                 _data(lo=lo, hi=hi, den=den, en1=ELEMENTS[lo][1], en2=ELEMENTS[hi][1]), col["text"])

def _w_ruler(lo, hi, den, rule, ml):
    thr = next((round(float(model.tree_.threshold[i]), 3) for i in range(model.tree_.node_count)
                if model.tree_.children_left[i] != -1 and int(model.tree_.feature[i]) == 2), None)
    msg = f"Simple rule: {LABELS[rule]}.  Model: {LABELS[ml]}."
    if rule != ml:
        msg += " The model also checks for a metal."
    return _page(_canvas(720, 300), JS_COMMON + JS_RULER,
                 _data(pair=f"{lo} \u2013 {hi}", den=den, thr=thr, msg=msg), col["text"])

def _w_tree(f, pair):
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
    return _page(_canvas(720, 380), JS_COMMON + JS_TREE,
                 _data(nodes=nodes, path=[int(i) for i in path], vals=vals, pair=pair, labels=LABELS), col["text"])

def _show(html, height):
    try:
        components.html(html, height=height)
    except Exception as err:
        st.warning("This animation could not be shown here: " + str(err))

def show_animations(a, b, ml, f):
    lo, hi = _ordered(a, b)
    den = f[2]
    st.subheader("See it happen")
    t1, t2, t3, t4 = st.tabs(["⚡ Electrons", "🪢 Tug of war", "🌳 Decision tree", "📏 ΔEN scale"])
    with t1:
        en1, en2 = ELEMENTS[lo][1], ELEMENTS[hi][1]
        if ml == "ionic":
            st.markdown(f"**What you are seeing:** {hi} (EN {en2:.2f}) has a much higher electronegativity than {lo} (EN {en1:.2f}), so ΔEN = {den:.2f}. The bigger arrow on {hi} shows its stronger pull on the valence electron. {lo} **loses** the electron (**oxidation**) and becomes a **cation** (+). {hi} **gains** it (**reduction**) and becomes an **anion** (−). The **electrostatic attraction** between the oppositely charged ions is the **ionic bond**.")
        elif ml == "polar":
            st.markdown(f"**What you are seeing:** {lo} and {hi} **share valence electrons**, but {hi} (EN {en2:.2f}) pulls harder than {lo} (EN {en1:.2f}), as the bigger arrow shows. The **electron density** shifts toward {hi}, giving it a partial negative charge (**δ−**) and {lo} a partial positive charge (**δ+**). This separation of charge is a **dipole moment**. No electron is fully transferred, so the bond is **polar covalent**.")
        else:
            st.markdown(f"**What you are seeing:** {lo} (EN {en1:.2f}) and {hi} (EN {en2:.2f}) pull on the shared valence electrons almost equally (ΔEN = {den:.2f}). The **electron density** stays evenly distributed between the nuclei, so there is no **dipole** and no partial charges: a **nonpolar covalent** bond.")
        _show(_w_electrons(lo, hi, ml, den), 345)
    with t2:
        st.markdown(f"**What you are seeing:** electronegativity (EN) is how hard an atom pulls shared electrons, like a player in a tug-of-war. Each arrow is one atom's pull, and the red knot moves toward the stronger atom. The bigger the difference ΔEN = {den:.2f}, the further the knot moves. The common cut-offs are 0.4 and 1.7, but they are conventions, not physical laws.")
        _show(_w_tug(lo, hi, den), 265)
    with t3:
        st.markdown("**What you are seeing:** this is the real tree the model learned from the 70 examples. Watch your pair (the yellow tag) travel down it one yes/no question at a time. The box where it stops is the prediction.")
        _show(_w_tree(f, f"{lo} – {hi}"), 400)

    with t4:
        st.markdown(f"**What you are seeing:** the bond type depends on ΔEN, the difference in electronegativity. On the scale, ΔEN < 0.4 is usually nonpolar covalent, 0.4 to 1.7 polar covalent, and above 1.7 ionic. These cut-offs are conventions, not physical laws. The dashed line is the cut-off the model learned from the 70 examples, and the model also checks for a metal, so its answer can differ from the simple rule (for example H–F).")
        _show(_w_ruler(lo, hi, den, simple_rule(den), ml), 320)


st.set_page_config(page_title="Bond Predictor", page_icon="⚛️", initial_sidebar_state="expanded")

# ---- THEMES: pick one from the sidebar, or choose "Custom" to set every color yourself ----
THEMES = {
    "Ocean":    {"primary": "#0B8484", "bg": "#EEF2F8", "box": "#FFFFFF", "text": "#1E293B"},
    "Midnight": {"primary": "#2DD4BF", "bg": "#0E1626", "box": "#16233A", "text": "#E5ECF6"},
    "Sunset":   {"primary": "#C2410C", "bg": "#FFF4EA", "box": "#FFFFFF", "text": "#3B1F14"},
    "Violet":   {"primary": "#6D28D9", "bg": "#F3EFFA", "box": "#FFFFFF", "text": "#231942"},
    "Forest":   {"primary": "#15803D", "bg": "#EEF6F0", "box": "#FFFFFF", "text": "#14301F"},
    "Rose":     {"primary": "#BE185D", "bg": "#FFF1F5", "box": "#FFFFFF", "text": "#4A1A2C"},
    "Nebula":   {"primary": "#A78BFA", "bg": "#120B24", "box": "#1F1538", "text": "#EDE9FE"},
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
    st.markdown("### 🎨 Theme")
    choice = st.selectbox("Theme", list(THEMES) + ["Custom"], label_visibility="collapsed")
    if choice == "Custom":
        base = THEMES["Ocean"]
        with st.expander("Pick your colors", expanded=True):
            col = {
                "primary": st.color_picker("Buttons", base["primary"]),
                "bg": st.color_picker("Page", base["bg"]),
                "box": st.color_picker("Boxes", base["box"]),
                "text": st.color_picker("Text", base["text"]),
            }
    else:
        col = THEMES[choice]
    st.markdown(
        "<div style='display:flex;gap:8px;margin-top:6px'>"
        + "".join(f"<span style='width:26px;height:26px;border-radius:50%;background:{col[k]};"
                  "border:2px solid rgba(128,128,128,.45);display:inline-block'></span>"
                  for k in ("primary", "bg", "box", "text"))
        + "</div>", unsafe_allow_html=True)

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
section[data-testid="stSidebar"] {background-color: @BOX@; border-right: 1px solid rgba(128,128,128,.25);}
section[data-testid="stSidebar"] > div {padding-top: 1rem;}
section[data-testid="stSidebar"] h3 {margin-bottom: 4px; font-size: 1.15rem;}
button[data-baseweb="tab"] p {color: @TEXT@;}
div[data-baseweb="tab-highlight"] {background-color: @PRIMARY@;}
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
