const fs=require('node:fs');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
(async()=>{
  const url=fs.readFileSync('work/webcam-site.txt','utf8').trim();
  assert(url.startsWith('http://127.0.0.1:'));
  const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try {
    const page=await browser.newPage();
    await page.goto(url+'wear');
    await page.getByRole('button',{name:'PC 원본 웹캠 시작'}).click();
    await page.waitForFunction(()=>document.querySelector('#overlay').naturalWidth>0 || !document.querySelector('#camera').disabled, {timeout:30000});
    assert(await page.locator('#overlay').isVisible(),await page.locator('#hint').textContent());
    await page.waitForFunction(()=> document.querySelector('#person').textContent!=='—');
    console.log('PASS: real camera stream, native overlays received');
    await page.getByRole('button',{name:'카메라 종료'}).click();
    assert(await page.locator('#overlay').isHidden());
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
