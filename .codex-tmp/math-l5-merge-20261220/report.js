
    const merged = JSON.parse(document.querySelector('#report-data').textContent);
    function saveFile(name, content, type) {
      const url = URL.createObjectURL(new Blob([content], {type}));
      const link = document.createElement('a'); link.href = url; link.download = name;
      document.body.appendChild(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1500);
    }
    document.querySelector('#download-json').onclick = () => saveFile('math_L5_merged_data.json', JSON.stringify(merged,null,2),'application/json');
    document.querySelector('#download-csv').onclick = () => {
      const quote = x => '"' + String(x).replace(/"/g, '""') + '"';
      const csv = [merged.csv_headers, ...merged.csv_rows].map(r => r.map(quote).join(',')).join('\r\n');
      saveFile('math_L5_accuracy.csv','\ufeff'+csv,'text/csv;charset=utf-8');
    };
    