import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'
import type { ComponentProps } from 'react'

const styles = cva(
  'inline-flex shrink-0 items-center justify-center whitespace-nowrap font-medium gap-2 rounded-md text-[13px] transition focus-visible:outline-2 focus-visible:outline-black disabled:opacity-40 disabled:pointer-events-none cursor-pointer [&_svg]:shrink-0 [&_svg]:size-4',
  {
    variants: {
      variant: {
        default: 'bg-linear-to-b from-neutral-700 to-neutral-900 text-white shadow-xs hover:from-neutral-800 hover:to-black',
        outline: 'bg-white border border-neutral-200 text-neutral-800 shadow-xs hover:border-neutral-400',
        ghost: 'text-neutral-600 hover:text-black hover:bg-neutral-100',
        secondary: 'bg-neutral-800 text-white hover:bg-black',
      },
      size: {
        default: 'h-9 px-3',
        sm: 'h-8 px-2.5',
        icon: 'size-8 p-0',
      },
    },
    defaultVariants: { variant: 'default', size: 'default' },
  },
)

type Props = ComponentProps<'button'> & VariantProps<typeof styles> & { asChild?: boolean }
export function Button({ className, variant, size, asChild, ...props }: Props) {
  const Comp = asChild ? Slot : 'button'
  return (
    <Comp data-slot="button" className={twMerge(clsx(styles({ variant, size }), className))} {...props} />
  )
}
