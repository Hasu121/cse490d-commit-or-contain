% ======================================================================
%  researchposter.cls   v1.3   (2026/12/17)
%  A research poster class for pdfLaTeX / Overleaf.
%
%  \documentclass[a0,portrait,columns=3]{researchposter}
%
%  Options
%    a0 | a1 | a2 | a3 | a4      paper size               (default a0)
%    portrait | landscape        orientation              (default portrait)
%    width=..., height=...       custom size, e.g. width=36in,height=48in
%    columns=N                   number of column units   (default 3)
%    textscale=X                 scales all text, e.g. 0.95 or 1.1
%    header=plain | band         title on white, or on a coloured band
%    charts                      also load pgfplots. Leave it out unless you draw
%                                \begin{axis} charts: it makes compiling slower
%
%  Every length and font size is tied to \pu ("poster unit"): 1 mm on A0,
%  0.71 mm on A1, and so on. The layout therefore keeps its proportions at
%  any size. Use \pu instead of mm in your own figures and spacing.
% ======================================================================
\NeedsTeXFormat{LaTeX2e}[2020/10/01]
\ProvidesClass{researchposter}[2026/12/17 v1.3 Research poster]

% ---- Options ---------------------------------------------------------
\RequirePackage{kvoptions}
\SetupKeyvalOptions{family=RP,prefix=RP@}
\newif\ifRP@landscape\newif\ifRP@charts
\def\RP@W{841mm}\def\RP@H{1189mm}
\DeclareVoidOption{a0}{\def\RP@W{841mm}\def\RP@H{1189mm}}
\DeclareVoidOption{a1}{\def\RP@W{594mm}\def\RP@H{841mm}}
\DeclareVoidOption{a2}{\def\RP@W{420mm}\def\RP@H{594mm}}
\DeclareVoidOption{a3}{\def\RP@W{297mm}\def\RP@H{420mm}}
\DeclareVoidOption{a4}{\def\RP@W{210mm}\def\RP@H{297mm}}
\DeclareVoidOption{charts}{\RP@chartstrue}
\DeclareVoidOption{portrait}{\RP@landscapefalse}
\DeclareVoidOption{landscape}{\RP@landscapetrue}
\DeclareStringOption{width}
\DeclareStringOption{height}
\DeclareStringOption[3]{columns}
\DeclareStringOption[1]{textscale}
\DeclareStringOption[plain]{header}
\ProcessKeyvalOptions*
\LoadClass{article}

\RequirePackage{xfp}
\newlength{\RP@pw}\newlength{\RP@ph}
\ifRP@landscape
  \setlength{\RP@pw}{\RP@H}\setlength{\RP@ph}{\RP@W}
\else
  \setlength{\RP@pw}{\RP@W}\setlength{\RP@ph}{\RP@H}
\fi
\ifx\RP@width\@empty\else\setlength{\RP@pw}{\RP@width}\fi
\ifx\RP@height\@empty\else\setlength{\RP@ph}{\RP@height}\fi

% scale = 1 on A0
\edef\RP@scale{\fpeval{round(sqrt((\RP@pw/841mm)*(\RP@ph/1189mm)),5)}}
\newlength{\pu}\setlength{\pu}{\RP@scale mm}
\newlength{\postermargin}\setlength{\postermargin}{38\pu}

\RequirePackage{geometry}
\newlength{\RP@topmargin}\setlength{\RP@topmargin}{30\pu}
\geometry{papersize={\RP@pw,\RP@ph},margin=\postermargin,
          top=\RP@topmargin,bottom=28\pu,noheadfoot,nomarginpar}
\pagestyle{empty}

% ---- Colours: change these in poster.tex with \definecolor ------------
\RequirePackage[table]{xcolor}
\definecolor{accent}{RGB}{214,31,132}     % main finding, sub-headings
\definecolor{second}{RGB}{30,102,204}     % takeaways, second data series
\definecolor{ink}{RGB}{24,24,28}          % text
\definecolor{softink}{RGB}{92,92,98}      % captions labels, axis text
\definecolor{rulegrey}{RGB}{200,200,204}  % rules
\definecolor{boxgrey}{RGB}{241,241,243}   % boxes
\colorlet{headingrule}{rulegrey}          % line under section headings

% ---- Fonts: Latin Modern (Computer Modern) ----------------------------
% LaTeX normally switches to a thin 17pt design at poster sizes, which is
% hard to read from a distance. Here the sturdier text design is scaled up.
\RequirePackage[T1]{fontenc}
\RequirePackage[utf8]{inputenc}
\RequirePackage{lmodern}
\RequirePackage{textcomp}
\DeclareFontFamily{T1}{rpr}{}
\DeclareFontShape{T1}{rpr}{m}{n}{<->ec-lmr9}{}
\DeclareFontShape{T1}{rpr}{m}{it}{<->ec-lmri9}{}
\DeclareFontShape{T1}{rpr}{m}{sl}{<->ec-lmro9}{}
\DeclareFontShape{T1}{rpr}{m}{sc}{<->ec-lmcsc10}{}
\DeclareFontShape{T1}{rpr}{bx}{n}{<->ec-lmbx12}{}
\DeclareFontShape{T1}{rpr}{bx}{it}{<->ec-lmbxi10}{}
\DeclareFontShape{T1}{rpr}{bx}{sl}{<->ec-lmbxo10}{}
\DeclareFontShape{T1}{rpr}{bx}{sc}{<->ssub*rpr/bx/n}{}
\DeclareFontShape{T1}{rpr}{b}{n}{<->ssub*rpr/bx/n}{}
\DeclareFontShape{T1}{rpr}{b}{it}{<->ssub*rpr/bx/it}{}
\DeclareFontFamily{TS1}{rpr}{}
\DeclareFontShape{TS1}{rpr}{m}{n}{<->ts1-lmr9}{}
\DeclareFontShape{TS1}{rpr}{m}{it}{<->ts1-lmri9}{}
\DeclareFontShape{TS1}{rpr}{bx}{n}{<->ts1-lmbx12}{}
\DeclareFontShape{TS1}{rpr}{bx}{it}{<->ts1-lmbxi10}{}
\DeclareFontFamily{OT1}{rpr}{}
\DeclareFontShape{OT1}{rpr}{m}{n}{<->rm-lmr9}{}
\DeclareFontShape{OT1}{rpr}{m}{it}{<->rm-lmri9}{}
\DeclareFontShape{OT1}{rpr}{bx}{n}{<->rm-lmbx12}{}
\DeclareFontFamily{OML}{rpmi}{\skewchar\font127 }
\DeclareFontShape{OML}{rpmi}{m}{it}{<->lmmi9}{}
\DeclareFontShape{OML}{rpmi}{b}{it}{<->lmmib10}{}
\DeclareFontFamily{OMS}{rpsy}{\skewchar\font48 }
\DeclareFontShape{OMS}{rpsy}{m}{n}{<->lmsy9}{}
\DeclareFontShape{OMS}{rpsy}{b}{n}{<->lmbsy10}{}
\DeclareFontFamily{OMX}{rpex}{}
\DeclareFontShape{OMX}{rpex}{m}{n}{<->lmex10}{}
\renewcommand{\rmdefault}{rpr}
\DeclareSymbolFont{operators}{OT1}{rpr}{m}{n}
\DeclareSymbolFont{letters}{OML}{rpmi}{m}{it}
\DeclareSymbolFont{symbols}{OMS}{rpsy}{m}{n}
\DeclareSymbolFont{largesymbols}{OMX}{rpex}{m}{n}
\SetSymbolFont{operators}{bold}{OT1}{rpr}{bx}{n}
\SetSymbolFont{letters}{bold}{OML}{rpmi}{b}{it}
\SetSymbolFont{symbols}{bold}{OMS}{rpsy}{b}{n}
\DeclareMathAlphabet{\mathrm}{OT1}{rpr}{m}{n}
\DeclareMathAlphabet{\mathbf}{OT1}{rpr}{bx}{n}
\DeclareMathAlphabet{\mathit}{OT1}{rpr}{m}{it}

\RequirePackage{amsmath,amssymb}
\normalfont
\RequirePackage[factor=600]{microtype}
\DeclareMicrotypeAlias{rpr}{lmr}
\renewcommand{\theequation}{\roman{equation}}   % tags (i), (ii), ...

% Text sizes in points on A0: \RP@mksize{command}{size}{leading}
\newcommand{\RP@mksize}[3]{%
  \edef\RP@a{\fpeval{round(#2*\RP@scale*\RP@textscale,3)}}%
  \edef\RP@b{\fpeval{round(#3*\RP@scale*\RP@textscale,3)}}%
  \edef\RP@do{\noexpand\renewcommand{\noexpand#1}{%
     \noexpand\@setfontsize\noexpand#1{\RP@a}{\RP@b}\noexpand\RP@mathskips}}%
  \RP@do}
\newcommand{\RP@mathskips}{%
  \abovedisplayskip .55\baselineskip plus .1\baselineskip
  \belowdisplayskip\abovedisplayskip
  \abovedisplayshortskip .3\baselineskip
  \belowdisplayshortskip .45\baselineskip}
\RP@mksize{\tiny}{17}{21}
\RP@mksize{\scriptsize}{20}{25}
\RP@mksize{\footnotesize}{23.5}{29.5}
\RP@mksize{\small}{27}{34}
\RP@mksize{\normalsize}{32}{41.5}
\RP@mksize{\large}{38}{48}
\RP@mksize{\Large}{50}{59}
\RP@mksize{\LARGE}{60}{70}
\RP@mksize{\huge}{82}{96}
\RP@mksize{\Huge}{116}{127}
\newcommand{\RP@bandsize}{}\RP@mksize{\RP@bandsize}{98}{110}  % title on the band
\normalfont\normalsize

\newlength{\RP@parskip}\setlength{\RP@parskip}{4.5\pu}
\setlength{\parindent}{0pt}\setlength{\parskip}{\RP@parskip}
\setlength{\topskip}{0pt}\setlength{\fboxsep}{0pt}
\raggedbottom
\emergencystretch=2em
\hyphenpenalty=400
\frenchspacing

% ---- Packages for content ----------------------------------------------
\RequirePackage{graphicx}
\RequirePackage{booktabs,tabularx,array}
\setlength{\heavyrulewidth}{.7\pu}\setlength{\lightrulewidth}{.4\pu}
\setlength{\cmidrulewidth}{.4\pu}\setlength{\arrayrulewidth}{.4\pu}
\setlength{\aboverulesep}{1.2\pu}\setlength{\belowrulesep}{1.6\pu}
\setlength{\tabcolsep}{6\pu}
\renewcommand{\arraystretch}{1.22}
\RequirePackage{enumitem}
\setlist{leftmargin=*,topsep=1\pu,itemsep=2.6\pu,parsep=0pt,partopsep=0pt,labelsep=3\pu}
\setlist[enumerate,1]{label=(\roman*),align=left,widest=iii}
\setlist[itemize,1]{label=\raisebox{.08em}{\textcolor{rulegrey!60!softink}{\textbullet}}}
\RequirePackage{caption}
\captionsetup{font=small,labelfont={bf},labelsep=period,
  justification=raggedright,singlelinecheck=false,skip=4\pu}
\captionsetup[table]{position=top}
\RequirePackage{qrcode}
\RequirePackage[skins]{tcolorbox}
\usetikzlibrary{arrows.meta,positioning,calc}
\edef\RP@do{\noexpand\tikzset{every picture/.append style={line width=\the\dimexpr.5\pu},
  >={Stealth[length=\the\dimexpr4.5\pu,width=\the\dimexpr3.6\pu]}}}\RP@do

% Flowchart styles: block, key block, note, flow (arrow), line
\tikzset{
  block/.style={fill=boxgrey,text=ink,rounded corners=2.5\pu,align=center,
    inner xsep=6\pu,inner ysep=1.9\pu,outer sep=0pt,font=\small,execute at begin node=\strut},
  key block/.style={block,fill=accent,text=white,font=\small\bfseries},
  note/.style={draw=rulegrey,fill=white,text=ink,rounded corners=2.5\pu,align=left,
    inner xsep=5\pu,inner ysep=4\pu,outer sep=0pt,font=\footnotesize,line width=.5\pu},
  flow/.style={->,draw=softink,line width=.7\pu},
  line/.style={-,draw=softink,line width=.7\pu},
}

% Default look for pgfplots charts (option charts)
\ifRP@charts
\RequirePackage{pgfplots}
\pgfplotsset{compat=1.17}
\usepgfplotslibrary{groupplots}
\pgfplotsset{
  every axis/.append style={
    axis lines=left, axis line style={-,draw=rulegrey,line width=.45\pu},
    tick style={draw=none}, tick align=outside,
    ymajorgrids, grid style={draw=rulegrey!55,line width=.3\pu},
    tick label style={font=\footnotesize,color=softink},
    label style={font=\footnotesize,color=ink},
    legend style={draw=none,fill=white,font=\footnotesize,
       legend cell align=left,nodes={inner xsep=2.5\pu,inner ysep=.9\pu}},
    legend image post style={line width=1.4\pu},
    legend image code/.code={\draw[##1](0,0)--(9\pu,0);},
    every axis plot/.append style={line width=1.2\pu,line join=round,line cap=round},
  },
  cycle list={{accent},{second},{softink}},
}
\fi

% ---- Figures and tables stay where you write them ----------------------
% \begin{figure} ... \end{figure} pasted from a paper works unchanged.
\newcommand{\RP@nofloat}[1]{%
  \renewenvironment{#1}[1][]%
    {\par\addvspace{3\pu plus .25fil}\begin{minipage}{\linewidth}%
     \captionsetup{type=#1}\centering}%
    {\end{minipage}\par\addvspace{3\pu plus .25fil}}%
  \renewenvironment{#1*}[1][]{\begin{#1}}{\end{#1}}}
\RP@nofloat{figure}
\RP@nofloat{table}

% \placeholder[height/width ratio]{text}: grey box where an image will go
\newcommand{\placeholder}[2][0.6]{%
  \begin{tikzpicture}
    \draw[rulegrey,fill=boxgrey,rounded corners=4\pu,line width=.6\pu,
      dash pattern=on 4\pu off 3\pu]
      (.3\pu,.3\pu) rectangle (\linewidth-.3\pu,#1\linewidth);
    \node[text=softink,align=center,font=\small,text width=.8\linewidth]
      at (.5\linewidth,.5*#1\linewidth) {#2};
  \end{tikzpicture}}

% ---- Information set in poster.tex --------------------------------------
\long\def\RP@nil{}
\newcommand{\RP@field}[1]{%
  \expandafter\let\csname RP@#1\endcsname\RP@nil
  \expandafter\newcommand\csname #1\endcsname[1]{%
    \long\expandafter\gdef\csname RP@#1\endcsname{##1}}}
\RP@field{subtitle}\RP@field{course}\RP@field{supervisor}\RP@field{institute}\RP@field{conference}\RP@field{posterid}
\RP@field{logoleft}\RP@field{logoright}
\RP@field{qrlink}\RP@field{qrcaption}
\RP@field{references}\RP@field{acknowledgements}\RP@field{contact}
\newcommand{\inst}[1]{\textsuperscript{#1}}

% ---- Full-width blocks ---------------------------------------------------
\newlength{\RP@used}\setlength{\RP@used}{0pt}
\newsavebox{\RP@box}\newsavebox{\RP@row}\newsavebox{\RP@foot}
\newcommand{\RP@out}[1]{% output a box and keep track of the height used
  \global\advance\RP@used\dimexpr\ht#1+\dp#1\relax
  \par\nointerlineskip\box#1\relax}
\newcommand{\RP@space}[1]{\par\global\advance\RP@used#1\relax\nointerlineskip\vskip#1\relax}

% Latin Modern Bold is spaced for small text, so display lines are tightened
\SetTracking[spacing={-60*,,}]{encoding=*,series=bx}{-12}
\newcommand{\RP@tight}{\lsstyle}
\newcommand{\RP@logo}[1]{%
  \ifx#1\RP@nil\else
    \IfFileExists{#1}%
      {\includegraphics[width=\linewidth,height=80\pu,keepaspectratio]{#1}}%
      {\begin{tikzpicture}
         \node[draw=rulegrey,fill=boxgrey,text=softink,rounded corners=4\pu,
           dash pattern=on 4\pu off 3\pu,line width=.6\pu,minimum width=88\pu,
           minimum height=62\pu,inner sep=0pt,align=center,font=\small]{Logo};
       \end{tikzpicture}}%
  \fi}

\renewcommand{\and}{\hskip 13\pu\relax}
\def\RP@band{band}
\renewcommand{\maketitle}{\ifx\RP@header\RP@band\RP@bandtitle\else\RP@plaintitle\fi}

% White tile, so that a logo or QR code stays readable on the band
\newtcolorbox{RP@tile}[1][]{enhanced,width=78\pu,arc=3.5\pu,boxrule=0pt,frame hidden,colback=white,
  colupper=black,boxsep=0pt,left=5\pu,right=5\pu,top=5\pu,bottom=5\pu,halign=center,valign=center,
  nobeforeafter,#1}
\newcommand{\RP@tilelogo}[1]{\begin{RP@tile}%
  \IfFileExists{#1}{\includegraphics[width=\linewidth,height=66\pu,keepaspectratio]{#1}}%
    {\vbox to 52\pu{\vfil\hbox to\linewidth{\hfil\color{softink}\small Logo\hfil}\vfil}}\end{RP@tile}}

% header=band: logo | title, course, supervisor, authors, institute | second logo or QR code
\newcommand{\RP@bandtitle}{%
  \setbox\RP@box\hbox to\textwidth{\hss
    \begin{tcolorbox}[enhanced,width=\paperwidth,sharp corners,boxrule=0pt,frame hidden,
        colback=accent,colupper=white,left=\postermargin,right=\postermargin,
        top=17\pu,bottom=17\pu,boxsep=0pt,nobeforeafter]\parskip0pt
      \def\RP@side{0pt}%
      \ifx\RP@logoleft\RP@nil\else\def\RP@side{78\pu}\fi
      \ifx\RP@logoright\RP@nil\else\def\RP@side{78\pu}\fi
      \ifx\RP@qrlink\RP@nil\else\def\RP@side{78\pu}\fi
      \begin{minipage}[c]{\RP@side}%
        \ifx\RP@logoleft\RP@nil\else\RP@tilelogo{\RP@logoleft}\fi\end{minipage}\hfil
      \begin{minipage}[c]{\dimexpr\textwidth-\RP@side-\RP@side-24\pu}%
        \centering\hyphenpenalty10000
        {\RP@bandsize\bfseries\RP@tight\@title\par}%
        \ifx\RP@subtitle\RP@nil\else\vskip 5\pu{\Large\RP@subtitle\par}\fi
        \ifx\RP@course\RP@nil\else\vskip 9\pu{\large\RP@course\par}\fi
        \ifx\RP@supervisor\RP@nil\else\vskip 9\pu{\large Supervisor: \RP@supervisor\par}\fi
        \vskip 6\pu{\Large\@author\par}%
        \ifx\RP@institute\RP@nil\else\vskip 5\pu{\normalsize\RP@institute\par}\fi
      \end{minipage}\hfil
      \begin{minipage}[c]{\RP@side}%
        \ifx\RP@logoright\RP@nil
          \ifx\RP@qrlink\RP@nil\else
            \begin{RP@tile}\expandafter\RP@qr\expandafter{\RP@qrlink}%
              \ifx\RP@qrcaption\RP@nil\else\par\vskip 4\pu{\footnotesize\RP@qrcaption\par}\fi
            \end{RP@tile}\fi
        \else\RP@tilelogo{\RP@logoright}\fi\end{minipage}%
    \end{tcolorbox}\hss}%
  % let the band start at the paper edge
  \setbox\RP@box\vbox to\dimexpr\ht\RP@box+\dp\RP@box-\RP@topmargin\relax{\vss\box\RP@box}%
  \RP@out{\RP@box}}

\newcommand{\RP@plaintitle}{%
  \setbox\RP@box\vbox{\hsize\textwidth\linewidth\hsize\parskip0pt\color{ink}%
    {\small\strut\RP@conference\hfill\RP@posterid\strut\par}%
    \nointerlineskip\vskip 2.5\pu
    \hrule height .5\pu
    \nointerlineskip\vskip 16\pu
    \def\RP@side{0pt}%
    \ifx\RP@logoleft\RP@nil\else\def\RP@side{94\pu}\fi
    \ifx\RP@logoright\RP@nil\else\def\RP@side{94\pu}\fi
    \hbox to\hsize{%
      \begin{minipage}[c]{\RP@side}\raggedright\RP@logo{\RP@logoleft}\end{minipage}\hfil
      \begin{minipage}[c]{\dimexpr\textwidth-\RP@side-\RP@side-14\pu}%
        \centering\hyphenpenalty10000
        {\Huge\bfseries\RP@tight\@title\par}%
        \ifx\RP@subtitle\RP@nil\else\vskip 8\pu{\LARGE\color{softink}\RP@subtitle\par}\fi
        \vskip 13\pu{\Large\@author\par}%
        \ifx\RP@institute\RP@nil\else\vskip 5\pu{\normalsize\color{softink}\RP@institute\par}\fi
      \end{minipage}\hfil
      \begin{minipage}[c]{\RP@side}\raggedleft\RP@logo{\RP@logoright}\end{minipage}}%
  }%
  \RP@out{\RP@box}\RP@space{17\pu}}

% \keymessage[label]{text}: the coloured band with the one thing to remember
\newcommand{\keymessage}[2][Main finding]{%
  \setbox\RP@box\hbox to\textwidth{\hss
    \begin{tcolorbox}[enhanced,width=\paperwidth,sharp corners,boxrule=0pt,frame hidden,
        colback=accent,colupper=white,left=\postermargin,right=\postermargin,
        top=15\pu,bottom=15\pu,boxsep=0pt,nobeforeafter]%
      \def\RP@qw{0pt}\ifx\RP@qrlink\RP@nil\else\def\RP@qw{92\pu}\fi
      \begin{minipage}[c]{\dimexpr\textwidth-\RP@qw}%
        \raggedright\hyphenpenalty10000
        {\normalsize\bfseries #1\par}\vskip 5\pu
        {\huge\bfseries\RP@tight#2\par}%
      \end{minipage}%
      \ifx\RP@qrlink\RP@nil\else
        \hfill\begin{minipage}[c]{62\pu}\centering
          \begin{tcolorbox}[enhanced,width=62\pu,arc=3\pu,boxrule=0pt,frame hidden,
            colback=white,colupper=black,boxsep=0pt,left=5\pu,right=5\pu,top=5\pu,bottom=5\pu,
            nobeforeafter]\expandafter\RP@qr\expandafter{\RP@qrlink}\end{tcolorbox}%
          \ifx\RP@qrcaption\RP@nil\else\par\vskip 3.5\pu{\footnotesize\RP@qrcaption\par}\fi
        \end{minipage}%
      \fi
    \end{tcolorbox}\hss}%
  \RP@out{\RP@box}}
\newcommand{\RP@qr}[1]{\qrcode[height=52\pu,level=M]{#1}}

% ---- Columns ----------------------------------------------------------------
% \begin{postercolumns}[share of the remaining height]
%   \begin{pcolumn}[column units to span] ... \end{pcolumn}
% \end{postercolumns}
\newlength{\columngap}\setlength{\columngap}{22\pu}
\newlength{\sectiongap}\setlength{\sectiongap}{13\pu}
\newlength{\RP@rowht}\newlength{\RP@colw}\newlength{\RP@free}
\newcount\RP@colno
\newif\ifRP@firstcol\newif\ifRP@firstsec\RP@firstsectrue
\newif\ifRP@footdone\newif\ifRP@hasfoot

\newenvironment{postercolumns}[1][1]{%
  \RP@makefoot
  \RP@space{17\pu}%
  \setlength{\RP@rowht}{\dimexpr\textheight-\RP@used-\ht\RP@foot-\dp\RP@foot-\ifRP@hasfoot14\pu\else0pt\fi-1pt}%
  \setlength{\RP@rowht}{#1\RP@rowht}%
  \RP@firstcoltrue
  \setbox\RP@row\hbox to\textwidth\bgroup\ignorespaces}%
 {\unskip\hss\egroup\RP@out{\RP@row}}

\newenvironment{pcolumn}[1][1]{%
  \unskip\ifRP@firstcol\else\hskip\columngap\fi\global\RP@firstcolfalse
  \global\advance\RP@colno1
  \setlength{\RP@colw}{\dimexpr(\textwidth+\columngap)/\RP@columns*#1-\columngap}%
  \setbox\RP@box\vbox\bgroup\color@begingroup
    \hsize\RP@colw\@parboxrestore\textwidth\hsize\columnwidth\hsize
    \parskip\RP@parskip\color{ink}\normalsize\global\RP@firstsectrue\ignorespaces}%
 {\par\unskip\unskip\color@endgroup\egroup
  \setlength{\RP@free}{\dimexpr\RP@rowht-\ht\RP@box-\dp\RP@box}%
  \edef\RP@mm{\fpeval{round(abs(\RP@free/1mm),0)}}%
  \ifdim\RP@free<0pt
    \ClassWarningNoLine{researchposter}{Column \the\RP@colno\space is too long by
      \RP@mm\space mm. Cut text or shrink a figure}%
  \else
    \typeout{researchposter: column \the\RP@colno\space is \fpeval{round(100-100*\RP@free/\RP@rowht,0)}
      percent full (\RP@mm\space mm free)}%
  \fi
  % Small leftover space is shared between sections so that columns end level.
  % A column with a lot of room left is simply aligned to the top.
  \vtop to\RP@rowht{\hrule height0pt\unvbox\RP@box\vskip0pt
    \ifdim\RP@free>.1\RP@rowht\vskip0pt plus1fill\fi
    \ifdim\RP@free<0pt\vskip0pt minus1fill\fi}%
  \ignorespacesafterend}

% ---- Headings ------------------------------------------------------------------
\setcounter{secnumdepth}{0}
\renewcommand{\section}{\@ifstar\RP@section\RP@section}
\newcommand{\RP@section}[1]{\par
  \ifRP@firstsec\else\vskip\sectiongap\vskip0pt plus1fil\relax\fi\global\RP@firstsecfalse
  {\parskip0pt\Large\bfseries\hyphenpenalty10000\raggedright\strut#1\par}%
  \nobreak\nointerlineskip\vskip 1.2\pu
  {\color{headingrule}\hrule height .9\pu}%
  \nobreak\nointerlineskip\vskip 3.5\pu}
\renewcommand{\subsection}{\@ifstar\RP@subsection\RP@subsection}
\newcommand{\RP@subsection}[1]{\par\addvspace{9\pu plus .25fil}%
  {\parskip0pt\color{accent}\bfseries\raggedright#1\par}\nobreak}

% ---- Content blocks ---------------------------------------------------------------
% highlight: light-grey rounded box with bold text
\newtcolorbox{highlight}[1][]{enhanced,colback=boxgrey,colupper=ink,frame hidden,boxrule=0pt,
  arc=4\pu,boxsep=0pt,left=8\pu,right=8\pu,top=7\pu,bottom=8\pu,before skip=7\pu,after skip=9\pu,
  fontupper=\bfseries,before upper={\raggedright\hyphenpenalty10000 \def\RP@t{#1}\ifx\RP@t\@empty\else
    {\color{accent}\small#1\par}\vskip 2.5\pu\fi}}

% \takeaway{...}: the closing line of a section
\newcommand{\takeaway}[1]{\par\addvspace{5\pu plus .25fil}{\color{second}\textbf{Takeaway:} #1\par}}

% \sidebyside[left share]{left}{right}
\newcommand{\sidebyside}[3][0.5]{\par\addvspace{2\pu plus .25fil}%
  \begingroup\setlength{\RP@free}{\linewidth}%
  \hbox to\linewidth{%
    \begin{minipage}[t]{\dimexpr#1\RP@free-.5\columngap}\vspace{0pt}\parskip\RP@parskip
      \global\RP@firstsectrue#2\end{minipage}\hfil
    \begin{minipage}[t]{\dimexpr\RP@free-#1\RP@free-.5\columngap}\vspace{0pt}\parskip\RP@parskip
      \global\RP@firstsectrue#3\end{minipage}}%
  \endgroup\global\RP@firstsecfalse\par\addvspace{2\pu plus .25fil}}

% steps: numbered boxes joined by arrows. \step{Title}{What happens}
\newcount\RP@stepn\newcount\RP@stepi
\newlength{\RP@stepw}\newlength{\RP@steph}\newlength{\RP@stepgap}
\newtcolorbox{RP@stepbox}[1][]{enhanced,width=\RP@stepw,colback=boxgrey,colupper=ink,frame hidden,
  boxrule=0pt,arc=4\pu,boxsep=0pt,left=6\pu,right=6\pu,top=6\pu,bottom=7\pu,nobeforeafter,
  box align=center,#1}
\newcommand{\RP@steptext}{\raggedright\hyphenpenalty10000\parskip0pt
  {\color{accent}\bfseries(\romannumeral\RP@stepi)\par}\vskip .5\pu
  {\bfseries\csname RP@st\the\RP@stepi\endcsname\par}\vskip 2\pu
  {\small\csname RP@sd\the\RP@stepi\endcsname\par}}
\newenvironment{steps}{\RP@stepn0
  \newcommand{\step}[2]{\advance\RP@stepn1
    \expandafter\def\csname RP@st\the\RP@stepn\endcsname{##1}%
    \expandafter\def\csname RP@sd\the\RP@stepn\endcsname{##2}\ignorespaces}\ignorespaces}%
 {\par\addvspace{3\pu}\setlength{\RP@stepgap}{15\pu}\setlength{\RP@steph}{0pt}%
  \setlength{\RP@stepw}{\dimexpr(\linewidth+\RP@stepgap)/\RP@stepn-\RP@stepgap}%
  \RP@stepi0
  \loop\advance\RP@stepi1
    \setbox0\hbox{\begin{RP@stepbox}\RP@steptext\end{RP@stepbox}}%
    \ifdim\dimexpr\ht0+\dp0>\RP@steph\setlength{\RP@steph}{\dimexpr\ht0+\dp0}\fi
  \ifnum\RP@stepi<\RP@stepn\repeat
  \RP@stepi0
  \hbox to\linewidth{\loop\advance\RP@stepi1
    \begin{RP@stepbox}[height=\RP@steph]\RP@steptext\end{RP@stepbox}%
  \ifnum\RP@stepi<\RP@stepn
    \hfil\begin{tikzpicture}[baseline=0pt]
      \draw[->,softink,line width=.8\pu](-5.5\pu,0)--(5.5\pu,0);\end{tikzpicture}\hfil
  \repeat}%
  \par\vskip 9\pu plus .25fil}

% barpanels: one small bar chart per metric, each with its own scale.
% \begin{barpanels}{Method A,Method B,Proposed}
%   \barpanel{Metric}{lower is better}{0.62,0.55,0.41}
% \end{barpanels}
% The last method is drawn in the colour "second". Negative values work too.
% When all panels show the same metric, give them one shared scale by adding
% the largest value first: \begin{barpanels}[0.4]{Method A,Method B,Proposed}
\newcount\RP@panels
\newenvironment{barpanels}[2][0]{\RP@panels0 \def\RP@names{#2}\def\RP@shared{#1}%
  \newcommand{\barpanel}[3]{\advance\RP@panels1
    \expandafter\def\csname RP@bt\the\RP@panels\endcsname{##1}%
    \expandafter\def\csname RP@bs\the\RP@panels\endcsname{##2}%
    \expandafter\def\csname RP@bv\the\RP@panels\endcsname{##3}\ignorespaces}\ignorespaces}%
 {\par\begin{tikzpicture}[x=.01\linewidth,y=1\pu,every node/.style={inner sep=0pt,font=\footnotesize}]
  \foreach \n [count=\r] in \RP@names {\node[anchor=east,text=softink] at (19,-19*\r) {\n};\xdef\RP@rows{\r}}%
  \edef\RP@pw{\fpeval{80/\RP@panels}}%
  \foreach \p in {1,...,\the\RP@panels}{%
    \edef\RP@v{\csname RP@bv\p\endcsname}%
    \edef\RP@hi{\fpeval{max(0,\RP@shared,\RP@v)}}\edef\RP@lo{\fpeval{min(0,\RP@v)}}%
    \edef\RP@sc{\fpeval{.66*\RP@pw/(\RP@hi-\RP@lo)}}%
    \edef\RP@xb{\fpeval{21+(\p-1)*\RP@pw-\RP@lo*\RP@sc}}%
    \node[anchor=base west] at (\fpeval{21+(\p-1)*\RP@pw},8) {\textbf{\csname RP@bt\p\endcsname}};
    \node[anchor=base west,text=softink] at (\fpeval{21+(\p-1)*\RP@pw},-3) {\csname RP@bs\p\endcsname};
    \foreach \v [count=\r] in \RP@v {%
      \ifnum\r=\RP@rows\relax\colorlet{RP@bar}{second}\else\colorlet{RP@bar}{softink!55}\fi
      \fill[RP@bar] (\RP@xb,-19*\r-4.5) rectangle (\fpeval{\RP@xb+\v*\RP@sc},-19*\r+4.5);
      \node[anchor=west,text=ink] at ([xshift=2.5\pu]\fpeval{\RP@xb+max(0,\v)*\RP@sc},-19*\r) {$\v$};}%
    \draw[rulegrey,line width=.45\pu] (\RP@xb,-10) -- (\RP@xb,-19*\RP@rows-9);}%
  \path (0,0) -- (100,0);
  \end{tikzpicture}\par}

% ---- References, acknowledgements, contact ------------------------------------------
% Works with typed entries or with \bibliographystyle + \bibliography.
\newif\ifRP@infoot
\renewenvironment{thebibliography}[1]{%
  \ifRP@infoot\else\small\fi
  \begin{enumerate}[label={[\arabic*]},ref=\arabic*,itemsep=1.4\pu,topsep=0pt,labelsep=2\pu]%
  \let\c@enumiv\c@enumi\sloppy}{\end{enumerate}}
\def\@bibitem#1{\item\if@filesw\immediate\write\@auxout
  {\string\bibcite{#1}{\the\value{enumi}}}\fi\ignorespaces}
\providecommand{\newblock}{\hskip .11em plus .33em minus .07em}

\newcommand{\RP@footpart}[2]{{\small\bfseries\strut#1\par}\vskip 1\pu{\footnotesize#2\par}}
\newcommand{\RP@footcol}[2]{\begin{minipage}[t]{\dimexpr\RP@colw*#1-\columngap}\vspace{0pt}#2\end{minipage}}
\newcommand{\RP@footack}{\ifx\RP@acknowledgements\RP@nil\else
  \raggedright\RP@footpart{Acknowledgements}{\RP@acknowledgements}\fi}
\newcommand{\RP@footcon}{\ifx\RP@contact\RP@nil\else
  \raggedright\RP@footpart{Contact}{\RP@contact}\fi}
\newcommand{\RP@footref}{\ifx\RP@references\RP@nil\else
  \RP@footpart{References}{\RP@references}\fi}
% The footer follows the column grid: references take two units (one if there
% are only two), acknowledgements and contact share what is left.
\newcommand{\RP@makefoot}{\ifRP@footdone\else\global\RP@footdonetrue
  \RP@hasfootfalse
  \ifx\RP@references\RP@nil\else\RP@hasfoottrue\fi
  \ifx\RP@acknowledgements\RP@nil\else\RP@hasfoottrue\fi
  \ifx\RP@contact\RP@nil\else\RP@hasfoottrue\fi
  \ifRP@hasfoot
  \global\setbox\RP@foot\vbox{\RP@infoottrue\hsize\textwidth\linewidth\hsize\parskip0pt\color{ink}%
    {\color{rulegrey}\hrule height .9\pu}\vskip 6\pu
    \edef\RP@n{\fpeval{max(2,min(4,\RP@columns))}}%
    \setlength{\RP@colw}{\dimexpr(\textwidth+\columngap)/\RP@n}%
    \hbox to\hsize{%
      \ifcase\RP@n\or\or
        \RP@footcol{1}{\RP@footref}\hfil\RP@footcol{1}{\RP@footack\vskip 4\pu\RP@footcon}%
      \or
        \RP@footcol{2}{\RP@footref}\hfil\RP@footcol{1}{\RP@footack\vskip 4\pu\RP@footcon}%
      \or
        \RP@footcol{2}{\RP@footref}\hfil\RP@footcol{1}{\RP@footack}\hfil\RP@footcol{1}{\RP@footcon}%
      \fi}}\fi\fi}
\AtEndDocument{\RP@makefoot\par\nointerlineskip\vfill\box\RP@foot
  \clearpage\ifnum\value{page}>2\ClassWarningNoLine{researchposter}{The poster runs onto a second page}\fi}

\endinput
