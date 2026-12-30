BEGIN { FS="," }
NR>1 && $1 !~ /^(upload|download|embedding|distance|original_map|custom_map)$/ {
  label[++n]=$1 "   B=" $2; speed[n]=$5; if ($5>peak) peak=$5
}
END {
 print "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"780\" height=\"" (n*25+60) "\"><rect width=\"100%\" height=\"100%\" fill=\"white\"/><g font-family=\"monospace\" fill=\"#10273c\"><text x=\"15\" y=\"26\" font-size=\"17\">PaDiM · synthetic images per second</text>"
 for(i=1;i<=n;i++){
   y=25*i+27
   printf "<text x='15' y='%d'>%s</text><rect x='210' y='%d' width='%.2f' height='14' fill='%s'/><text x='682' y='%d'>%.1f</text>\n", y,label[i],y-12,450*speed[i]/peak,(label[i]~/cuda/?"#147960":"#37699a"),y,speed[i]
 }
 print "</g></svg>"
}
