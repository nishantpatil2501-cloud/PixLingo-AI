/**
 * Render the active photo + handwritten Caveat caption as a darkroom print PNG
 * and trigger a browser download.
 */
function wrapTextLines(ctx, text, maxWidth) {
  const words = (text || '').trim().split(/\s+/).filter(Boolean)
  if (!words.length) return []

  const lines = []
  let current = words[0]
  for (let i = 1; i < words.length; i++) {
    const candidate = `${current} ${words[i]}`
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate
    } else {
      lines.push(current)
      current = words[i]
    }
  }
  lines.push(current)
  return lines
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Could not load image for export.'))
    img.src = src
  })
}

export async function downloadPrintAsPng({ imageUrl, caption, fileName = 'darkroom-print' }) {
  // Wait briefly for Caveat webfont (don't hang if offline or slow)
  if (document.fonts?.ready) {
    await Promise.race([
      document.fonts.ready,
      new Promise((resolve) => setTimeout(resolve, 1500)),
    ])
  }

  const img = await loadImage(imageUrl)

  const printWidth = 1200
  const sidePad = 64
  const topPad = 64
  const innerWidth = printWidth - sidePad * 2

  // Preserve image aspect ratio cleanly (cap extreme tall images)
  const rawAspect = img.naturalHeight / Math.max(1, img.naturalWidth)
  const aspect = Math.min(1.35, Math.max(0.55, rawAspect))
  const photoHeight = Math.round(innerWidth * aspect)

  // Measure handwritten caption lines first so bottom margin fits generously
  const scratchCanvas = document.createElement('canvas')
  const scratchCtx = scratchCanvas.getContext('2d')
  const fontSize = 56
  const lineHeight = 68
  scratchCtx.font = `600 ${fontSize}px "Caveat", cursive`
  const lines = wrapTextLines(scratchCtx, caption || '', innerWidth - 40)
  const captionAreaHeight = Math.max(180, lines.length * lineHeight + 96)

  const printHeight = topPad + photoHeight + captionAreaHeight
  const canvas = document.createElement('canvas')
  canvas.width = printWidth
  canvas.height = printHeight
  const ctx = canvas.getContext('2d')

  // Warm print paper background (#F7F7F2)
  ctx.fillStyle = '#F7F7F2'
  ctx.fillRect(0, 0, printWidth, printHeight)

  // Subtle inset photo mat
  ctx.fillStyle = '#ECEAE2'
  ctx.fillRect(sidePad, topPad, innerWidth, photoHeight)

  // Draw image with object-fit: contain inside the photo mat
  const imgScale = Math.min(innerWidth / img.naturalWidth, photoHeight / img.naturalHeight)
  const drawW = img.naturalWidth * imgScale
  const drawH = img.naturalHeight * imgScale
  const drawX = sidePad + (innerWidth - drawW) / 2
  const drawY = topPad + (photoHeight - drawH) / 2
  ctx.drawImage(img, drawX, drawY, drawW, drawH)

  // Delicate hairline border around photo
  ctx.strokeStyle = 'rgba(36, 23, 28, 0.08)'
  ctx.lineWidth = 2
  ctx.strokeRect(sidePad, topPad, innerWidth, photoHeight)

  // Ink the handwritten caption across the bottom margin
  ctx.fillStyle = '#24171C'
  ctx.font = `600 ${fontSize}px "Caveat", cursive`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  const totalTextHeight = lines.length * lineHeight
  const startY = topPad + photoHeight + (captionAreaHeight - totalTextHeight) / 2 + lineHeight / 2 - 4
  lines.forEach((line, idx) => {
    ctx.fillText(line, printWidth / 2, startY + idx * lineHeight)
  })

  // Trigger download
  const baseName = fileName.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '-').slice(0, 48) || 'darkroom-print'
  const link = document.createElement('a')
  link.download = `${baseName}-darkroom.png`
  link.href = canvas.toDataURL('image/png')
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
}
